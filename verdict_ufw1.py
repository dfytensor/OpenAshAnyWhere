# -*- coding: utf-8 -*-
"""verdict_ufw1.py — UFW-1 机械判读脚本（按 REPORT_v35.md 预注册判据逐条判定，绝不事后改尺子）。
用法：python verdict_ufw1.py [--a /mnt/e/OpenASH_loom/ufw_a] [--c /mnt/e/OpenASH_loom/ufw_c]
判据：
  1. 主判据：终点 C 相对 A 的留出 ppl@384 降幅 >= 2.0%，且三长度均值降幅 >= 1.5%；
  2. 召回不受损：终点 C 五 gap 召回均值 - A >= -0.05；
  3. 键未塌缩（健康门）：终点 4 层 PKM 的 8 组子键平均活跃占比 >= 50% 且平均归一化熵 >= 0.65。
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load_run(d):
    recs = [json.loads(l_) for l_ in open(os.path.join(d, 'log.jsonl'), encoding='utf-8') if l_.strip()]
    full = [r for r in recs if r.get('full')]
    quick = {r['step']: r for r in recs if 'ppl384' in r and not r.get('full')}
    mdl = next((r for r in recs if r.get('msg') == 'model'), {})
    killed = next((r for r in recs if r.get('msg') == 'KILLED_BY_GATE'), None)
    return {'recs': recs, 'full': full, 'quick': quick, 'mdl': mdl, 'killed': killed}


def recall_mean(r):
    rc = r.get('recall') or {}
    return sum(rc.values()) / len(rc) if rc else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default='/mnt/e/OpenASH_loom/ufw_a')
    ap.add_argument('--c', default='/mnt/e/OpenASH_loom/ufw_c')
    a = ap.parse_args()

    ra, rc = load_run(a.a), load_run(a.c)
    print('=== UFW-1 Mechanical Verdict (A: GM-6 dense vs C: GM-6 + equal-FLOPs PKM 643M) ===')
    print('A: active=%s total=%s | full points=%d' % (
        f'{ra["mdl"].get("gpu_params", 0):,}', f'{ra["mdl"].get("total_params", 0):,}', len(ra['full'])))
    print('C: active=%s total=%s | full points=%d | killed=%s' % (
        f'{rc["mdl"].get("gpu_params", 0):,}', f'{rc["mdl"].get("total_params", 0):,}', len(rc['full']), rc['killed']))

    if rc['killed']:
        print('\nVERDICT: FAIL (C killed by gate at step %s)' % rc['killed'].get('step'))
        return

    assert ra['full'] and rc['full'], 'missing full evaluations'
    fa, fc = ra['full'][-1], rc['full'][-1]
    assert fa['step'] == fc['step'], 'step mismatch: A=%d vs C=%d' % (fa['step'], fc['step'])

    d384 = (fc['ppl384'] / fa['ppl384'] - 1.0) * 100.0
    d1024 = (fc['ppl1024'] / fa['ppl1024'] - 1.0) * 100.0
    d2048 = (fc['ppl2048'] / fa['ppl2048'] - 1.0) * 100.0
    dmean = (d384 + d1024 + d2048) / 3.0
    rma, rmc = recall_mean(fa), recall_mean(fc)
    drec = rmc - rma

    print('\n=== Final Full Eval (step %s, %.2fB tokens) ===' % (f'{fa["step"]:,}', fa['tokens'] / 1e9))
    print('  A (gm6): ppl %.4f / %.4f / %.4f | recall %+.4f' % (fa['ppl384'], fa['ppl1024'], fa['ppl2048'], rma))
    print('  C (pkm): ppl %.4f / %.4f / %.4f | recall %+.4f' % (fc['ppl384'], fc['ppl1024'], fc['ppl2048'], rmc))
    print('  Delta  : %+.2f%% / %+.2f%% / %+.2f%% (mean %+.2f%%) | recall %+.4f' % (d384, d1024, d2048, dmean, drec))

    # 趋势曲线
    print('\n=== Scaling Trend Along Data (C / A - 1 at common full steps) ===')
    fa_by = {r['step']: r for r in ra['full']}
    for r in rc['full']:
        st = r['step']
        if st in fa_by:
            b = fa_by[st]
            p384 = (r['ppl384'] / b['ppl384'] - 1.0) * 100.0
            p1024 = (r['ppl1024'] / b['ppl1024'] - 1.0) * 100.0
            p2048 = (r['ppl2048'] / b['ppl2048'] - 1.0) * 100.0
            print('  step %7s (%4.2fB): A %.3f / C %.3f | d384 %+6.2f%% | d1024 %+6.2f%% | d2048 %+6.2f%%' % (
                f'{st:,}', r['tokens'] / 1e9, b['ppl384'], r['ppl384'], p384, p1024, p2048))

    # 键健康度
    pkm_st = fc.get('pkm') or []
    n_side = (rc['mdl'].get('pkm_cfg') or {}).get('n_side', 512)
    if pkm_st:
        act_fracs = [s['active_k1'] / n_side for s in pkm_st] + [s['active_k2'] / n_side for s in pkm_st]
        ents = [s['ent_k1'] for s in pkm_st] + [s['ent_k2'] for s in pkm_st]
        mean_act = sum(act_fracs) / len(act_fracs)
        mean_ent = sum(ents) / len(ents)
        print('\n=== Final PKM Key Health ===')
        for s in pkm_st:
            print('  L%d: active_k %3d/%3d (ent %.3f/%.3f) | uniq %d/%d max_row %.4f | out/h %.4f | ||Wo|| %.3f' % (
                s['layer'], s['active_k1'], s['active_k2'], s['ent_k1'], s['ent_k2'],
                s['uniq_rows'], s['total_lookups'], s['max_row_share'], s['out_h_rms'], s['wo_norm']))
    else:
        mean_act, mean_ent = 0.0, 0.0

    c1 = (d384 <= -2.0) and (dmean <= -1.5)
    c2 = (drec >= -0.05)
    c3 = (mean_act >= 0.50) and (mean_ent >= 0.65)
    print('\n=== Criteria ===')
    print('  [1] Quality (d384 <= -2.0%% & dmean <= -1.5%%): %s (d384=%+.2f%%, dmean=%+.2f%%)' % ('PASS' if c1 else 'FAIL', d384, dmean))
    print('  [2] Recall  (drec >= -0.05)                 : %s (drec=%+.4f)' % ('PASS' if c2 else 'FAIL', drec))
    print('  [3] Key health (act >= 50%% & ent >= 0.65)  : %s (act=%.1f%%, ent=%.3f)' % ('PASS' if c3 else 'FAIL', mean_act * 100, mean_ent))
    print('\nOVERALL VERDICT: %s' % ('PASS (PKM equal-FLOPs memory established)' if (c1 and c2 and c3) else 'FAIL'))


if __name__ == '__main__':
    main()
