# -*- coding: utf-8 -*-
"""verdict_ds40.py — UFW-DS40 / UFW-DA40 的机械判读（按 REPORT_v35.md「预注册：UFW-LR / UFW-DS40 / UFW-DA40」；不事后改尺子）。
用法：python verdict_ds40.py
判据：
  1. 配对：DS40 对 DA40 的终点 ppl@384 改善 >= 2.0% 且三长度均值 >= 1.5% →「盘上容量在 22.2B token 上仍然有效」；
  2. 趋势：与 DS20 对 DA20 的差（由日志算出）相比，±1.5 个百分点内 → 持平；更负 → 继续放大；更接近 0 → 回落；
  3. 目标：DS40 的 BPB <= 1.1482（Gemma-3-1B-pt 在同一批留出文档上的 BPB）→「越过 Gemma-3-1B-pt」；并如实报告 DA40 是否也越过了它；
  4. 读数：DS40 对 DS20、DA40 对 DA20（第二段的数据效应）。
两条臂没都跑完时只输出读数并写明「待定」。两条运行都是接着训：步号从 832,731 起，终点是 1,804,589。"""
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = '/mnt/e/OpenASH_loom'
END, ORIGIN, GEMMA_BP = 1804589, 832731, 1.1482
T18, T40 = 10259260524, 11973305897


def load(name):
    p = os.path.join(R, name, 'log.jsonl')
    if not os.path.exists(p):
        return {'exists': False, 'full': [], 'last': None}
    recs = [json.loads(l_) for l_ in open(p, encoding='utf-8') if l_.strip()]
    full = [r for r in recs if r.get('full')]
    return {'exists': True, 'recs': recs, 'full': full, 'last': full[-1] if full else None,
            'done': any(r.get('msg') == 'done' for r in recs), 'killed': next((r for r in recs if r.get('msg') == 'KILLED_BY_GATE'), None),
            'cont': next((r for r in recs if r.get('msg') == 'continued'), None)}


def fin(r, end=END):
    return bool(r['exists'] and r['done'] and r['last'] and r['last']['step'] == end)


def bpb(name):
    p = os.path.join(R, name + '_bpb.out')
    if not os.path.exists(p):
        return float('nan')
    m = re.search(r'BPB ([\d.]+)', next((l_ for l_ in open(p, encoding='utf-8').read().splitlines() if l_.startswith(name + ' (')), ''))
    return float(m.group(1)) if m else float('nan')


def recall_mean(r):
    rc = r.get('recall') or {}
    return sum(rc.values()) / len(rc) if rc else float('nan')


def delta(c, a):
    d = [(c[k] / a[k] - 1.0) * 100.0 for k in ('ppl384', 'ppl1024', 'ppl2048')]
    return d[0], sum(d) / 3.0, recall_mean(c) - recall_mean(a)


ds20, da20, ds40, da40 = load('ufw_ds20'), load('ufw_da20'), load('ufw_ds40'), load('ufw_da40')
print('=== UFW-DS40 / UFW-DA40 Mechanical Verdict (continue on 21 unseen shards: %.2fB -> %.2fB tokens) ===' % (T18 / 1e9, (T18 + T40) / 1e9))
runs = {'DS20': ds20, 'DA20': da20, 'DS40': ds40, 'DA40': da40}
for k, r in runs.items():
    if not r['exists']:
        print('%s: not started' % k)
    elif not r['last']:
        print('%s: started, no full evaluation yet' % k)
    else:
        f = r['last']
        print('%s: step %s | ppl %.3f / %.3f / %.3f | recall %+.3f | BPB %.4f | done %s' % (
            k, format(f['step'], ','), f['ppl384'], f['ppl1024'], f['ppl2048'], recall_mean(f), bpb('ufw_' + k.lower()), r['done']))
for k, r in (('DS40', ds40), ('DA40', da40)):
    if r['exists'] and r['cont']:
        assert r['cont']['origin_step'] == ORIGIN, '%s did not continue from step %d' % (k, ORIGIN)
        print('%s continued from %s (%s new steps; first new part %s)' % (k, format(r['cont']['origin_step'], ','), format(r['cont']['new_steps'], ','),
                                                                        r['cont']['new_train_parts'][0]))
print()
if not (fin(ds20, ORIGIN) and fin(da20, ORIGIN)):        # first stage ends at ORIGIN (832,731), not at END
    print('PENDING: the first stage is not finished yet (DS20 finished: %s, DA20 finished: %s). No readout.' % (fin(ds20, ORIGIN), fin(da20, ORIGIN)))
    sys.exit(0)
ref = delta(ds20['last'], da20['last'])
print('First stage (10.26B tokens): DS20 vs DA20 = %+.2f%% (three-length mean %+.2f%%), recall %+.3f' % ref)
for c, a, k_new, k_old in ((ds40, ds20, 'ds40', 'ds20'), (da40, da20, 'da40', 'da20')):
    if fin(c):
        d = delta(c['last'], a['last'])
        print('Readout (not a criterion), data effect of the second stage, %s vs %s: ppl@384 %+.2f%% | BPB %.4f -> %.4f (%+.2f%%)' % (
            k_new.upper(), k_old.upper(), d[0], bpb('ufw_' + k_old), bpb('ufw_' + k_new), (bpb('ufw_' + k_new) / bpb('ufw_' + k_old) - 1.0) * 100.0))
print()
if ds40['killed']:
    print('OVERALL VERDICT: FAIL (DS40 killed by the kill-only gate at step %s)' % ds40['killed'].get('step'))
    sys.exit(0)
if not (fin(ds40) and fin(da40)):
    print('PENDING: the paired criterion needs both DS40 and DA40 to finish step %s. No pass/fail is declared.' % format(END, ','))
    sys.exit(0)
cur = delta(ds40['last'], da40['last'])
c1 = (cur[0] <= -2.0) and (cur[1] <= -1.5)
gap = cur[0] - ref[0]
trend = 'UNCHANGED (within +/-1.5 pp)' if abs(gap) <= 1.5 else ('KEEPS GROWING' if gap < 0 else 'SHRINKS')
b40, ba40 = bpb('ufw_ds40'), bpb('ufw_da40')
print('=== Criteria ===')
print('  [1] Paired at %.2fB tokens: DS40 vs DA40 = %+.2f%% (three-length mean %+.2f%%), recall %+.3f -> %s' % (
    (T18 + T40) / 1e9, cur[0], cur[1], cur[2], 'PASS' if c1 else 'FAIL'))
print('  [2] Trend vs 10.26B tokens (%+.2f%% -> %+.2f%%, difference %+.2f pp): %s' % (ref[0], cur[0], gap, trend))
print('  [3] Target: DS40 BPB %.4f vs Gemma-3-1B-pt %.4f -> %s ; DA40 BPB %.4f -> %s' % (
    b40, GEMMA_BP, 'PASSED (DS40 is below Gemma-3-1B-pt)' if b40 <= GEMMA_BP else 'not reached', ba40,
    'the dense twin is also below it' if ba40 <= GEMMA_BP else 'the dense twin is NOT below it'))
print()
print('OVERALL VERDICT: %s' % ('PASS (on-disk capacity still pays at %.1fB tokens)' % ((T18 + T40) / 1e9) if c1 else 'FAIL'))
print('  BPB: DA40 %.4f | DS40 %.4f | Gemma-3-1B-pt %.4f' % (ba40, b40, GEMMA_BP))
