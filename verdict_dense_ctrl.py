# -*- coding: utf-8 -*-
"""verdict_dense_ctrl.py — CTRL-1 机械判读（按 REPORT_v35.md「CTRL-1」预注册判据逐条判定，绝不事后改尺子）。

  python verdict_dense_ctrl.py --sanity    # 复现门：ctrl_2016_sanity 与 cm_0 的第 1 / 200 步 train loss 逐点一致（|Δ| ≤ 1e-3）
  python verdict_dense_ctrl.py             # 正对照读数与分类

读数：G(inter) = (ctrl_inter 终点 ppl@384 / cm_0 终点 ppl@384 − 1) × 100%，负数表示加宽 FFN 更好。
分类（按 ctrl_4096，先于结果写死）：
  CAPACITY_SENSITIVE   ：G ≤ −2.0% 且三长度均值降幅 ≥ 1.5%
                         → 344M 测试床能显示 ≥2% 量级的容量增益，可用于快速迭代路由（每臂约 1.3 小时）；三代 CM-MoE 的「没赢」是机制问题。
  CAPACITY_INSENSITIVE ：G > −1.0%
                         → 一般性容量（加宽 FFN）在这个数据量下换不来增益；任何等算力换容量的设计在此都显不出来，
                           三代的「没赢」既不支持也不反对任何结论；迭代转到 Ultra-FineWeb-zh（2.56B token）。
  INTERMEDIATE         ：其余 → 只能分辨 ≥2% 的效应，细于此的差异在此测试床上读不出。
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = '/mnt/e/OpenASH_loom'
BASE_DIR = os.path.join(ROOT, 'cm3_scale', 'cm3_0')
CTRL = os.path.join(ROOT, 'dense_ctrl')
ARMS = (('ctrl_3072', 3072), ('ctrl_4096', 4096))


def load(d):
    p = os.path.join(d, 'metrics.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def sanity():
    b, s = load(BASE_DIR), load(os.path.join(CTRL, 'ctrl_2016_sanity'))
    if not b or not s:
        print('SANITY FAIL: missing metrics (%s / %s)' % (bool(b), bool(s)))
        return 1
    ok = True
    for st in (1, 200):
        lb = next(r['train_loss'] for r in b['log'] if r['step'] == st)
        ls = next((r['train_loss'] for r in s['log'] if r['step'] == st), None)
        d = abs(lb - ls) if ls is not None else float('inf')
        good = d <= 1e-3
        ok &= good
        print('%s reproduction step %d: cm_0 %.5f | ctrl_2016 %.5f | |d| = %.2e' % ('PASS' if good else 'FAIL', st, lb, ls if ls is not None else float('nan'), d))
    print('REPRODUCTION GATE %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


def verdict():
    b = load(BASE_DIR)
    assert b, 'missing baseline cm3_0 metrics'
    base = {r['step']: r for r in b['log'] if 'ppl_384' in r}
    print('=== CTRL-1 Mechanical Verdict (positive control: wider dense FFN on the 344M MiniMind testbed) ===')
    print('baseline cm_0 (GM-6, inter 2016): %s params | final ppl %.4f / %.4f / %.4f | recall mean %+.5f' % (
        f'{b["active_params"]:,}', b['final_ppl_384'], b['final_ppl_1024'], b['final_ppl_2048'], b['recall_mean']))
    res = {}
    for tag, inter in ARMS:
        m = load(os.path.join(CTRL, tag))
        if not m:
            print('\n%s: MISSING (not run or failed)' % tag)
            continue
        d384 = (m['final_ppl_384'] / b['final_ppl_384'] - 1.0) * 100.0
        d1024 = (m['final_ppl_1024'] / b['final_ppl_1024'] - 1.0) * 100.0
        d2048 = (m['final_ppl_2048'] / b['final_ppl_2048'] - 1.0) * 100.0
        dmean = (d384 + d1024 + d2048) / 3.0
        res[tag] = {'inter': inter, 'd384': d384, 'dmean': dmean, 'params': m['total_params'],
                    'param_ratio': m['param_ratio_vs_gm6'], 'recall_mean': m['recall_mean'], 'ms_per_step': m['ms_per_step']}
        print('\n%s (FFN inter %d): %s params (%.1f%% of GM-6) | FFN MACs/token %+.1f%% | %.0f ms/step | recall mean %s' % (
            tag, inter, f'{m["total_params"]:,}', 100.0 * (m['param_ratio_vs_gm6'] - 1.0),
            100.0 * (m['ffn_macs_per_token'] / (5 * 3 * 768 * 2016) - 1.0), m['ms_per_step'],
            ('%+.5f' % m['recall_mean']) if m['recall_mean'] is not None else '-'))
        print('  step  | base@384 |  wide@384 | G@384   | G@1024  | G@2048')
        for r in m['log']:
            if 'ppl_384' in r and r['step'] in base:
                bb = base[r['step']]
                print('  %5d | %8.3f | %9.3f | %+6.2f%% | %+6.2f%% | %+6.2f%%' % (
                    r['step'], bb['ppl_384'], r['ppl_384'],
                    (r['ppl_384'] / bb['ppl_384'] - 1.0) * 100.0, (r['ppl_1024'] / bb['ppl_1024'] - 1.0) * 100.0,
                    (r['ppl_2048'] / bb['ppl_2048'] - 1.0) * 100.0))
        print('  final : G@384 %+.2f%% | G@1024 %+.2f%% | G@2048 %+.2f%% | mean %+.2f%%' % (d384, d1024, d2048, dmean))

    print('\n=== Classification (pre-registered, decided by ctrl_4096 final) ===')
    if 'ctrl_4096' not in res:
        print('CLASS: UNDETERMINED (ctrl_4096 missing)')
        return 0
    d, dm = res['ctrl_4096']['d384'], res['ctrl_4096']['dmean']
    if d <= -2.0 and dm <= -1.5:
        cls = 'CAPACITY_SENSITIVE'
    elif d > -1.0:
        cls = 'CAPACITY_INSENSITIVE'
    else:
        cls = 'INTERMEDIATE'
    print('ctrl_4096 final G@384 = %+.2f%% | mean = %+.2f%%' % (d, dm))
    print('CLASS: %s' % cls)
    json.dump({'baseline': {k: b[k] for k in ('final_ppl_384', 'final_ppl_1024', 'final_ppl_2048', 'recall_mean')},
               'arms': res, 'class': cls}, open('verdict_dense_ctrl.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sanity', action='store_true')
    a = ap.parse_args()
    sys.exit(sanity() if a.sanity else verdict())
