# -*- coding: utf-8 -*-
"""verdict_ds20.py — UFW-DS20 / UFW-DA20 机械判读（按 REPORT_v35.md「预注册：UFW-DS20 / UFW-DA20」逐条判定，不事后改尺子）。
用法：python verdict_ds20.py [--da10 DIR] [--ds10 DIR] [--da20 DIR] [--ds20 DIR]
判据：
  1. 主判据（DA20 完赛后才有）：DS20 对 DA20 的终点 ppl@384 改善 >= 2.0%，且三长度均值 >= 1.5%
     →「盘上容量在 4 倍数据上仍然有效」；
  2. 趋势：DS20−DA20 的差与 DS10−DA10 的差（两边都由日志算出）相比：相差在 ±1.5 个百分点内 → 持平；
     更负 → 继续放大；更接近 0 → 回落；
  3. 数据效应（只是读数，不是判据）：DS20 对 DS10、DA20 对 DA10 的终点 ppl 与 BPB。
DA20 尚未完成时只输出读数，并明确写出「主判据待定」，不给出通过与否的结论。"""
import argparse
import json
import math
import os
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
LINE_384, LINE_MEAN, BAND = 2.0, 1.5, 1.5
STEPS = 832731          # 18 shards (1-9 + 11-19), 26,647,422 windows of 385 // 32


def load_run(d):
    p = os.path.join(d, 'log.jsonl')
    if not os.path.exists(p):
        return {'exists': False, 'full': [], 'last': None, 'steps': 0, 'done': False, 'killed': None}
    recs = [json.loads(l_) for l_ in open(p, encoding='utf-8') if l_.strip()]
    full = [r for r in recs if r.get('full')]
    return {'exists': True, 'recs': recs, 'full': full, 'last': full[-1] if full else None,
            'steps': next((r['steps'] for r in recs if r.get('msg') == 'data'), 0),
            'done': any(r.get('msg') == 'done' for r in recs),
            'killed': next((r for r in recs if r.get('msg') == 'KILLED_BY_GATE'), None)}


def finished(r):
    return bool(r['exists'] and r['done'] and r['last'] and r['last']['step'] == r['steps'])


def recall_mean(r):
    rc = r.get('recall') or {}
    return sum(rc.values()) / len(rc) if rc else float('nan')


def bpb(d):
    p = d + '_bpb.out'
    name = os.path.basename(d.rstrip('/\\'))
    if not os.path.exists(p):
        return float('nan')
    line = next((l_ for l_ in open(p, encoding='utf-8').read().splitlines() if l_.startswith(name + ' (')), '')
    m = re.search(r'BPB ([\d.]+)', line)
    return float(m.group(1)) if m else float('nan')


def deltas(c, a):
    """(d384, three-length mean, recall difference) in percent / nats, c relative to a."""
    d = [(c[k] / a[k] - 1.0) * 100.0 for k in ('ppl384', 'ppl1024', 'ppl2048')]
    return d[0], sum(d) / 3.0, recall_mean(c) - recall_mean(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--da10', default='/mnt/e/OpenASH_loom/ufw_da10')
    ap.add_argument('--ds10', default='/mnt/e/OpenASH_loom/ufw_ds10')
    ap.add_argument('--da20', default='/mnt/e/OpenASH_loom/ufw_da20')
    ap.add_argument('--ds20', default='/mnt/e/OpenASH_loom/ufw_ds20')
    a = ap.parse_args()
    dirs = {'DA10': a.da10, 'DS10': a.ds10, 'DS20': a.ds20, 'DA20': a.da20}
    run = {k: load_run(v) for k, v in dirs.items()}
    bp = {k: bpb(v) for k, v in dirs.items()}

    print('=== UFW-DS20 / UFW-DA20 Mechanical Verdict (data doubled again: 9 -> 18 shards, 10-layer backbone) ===')
    for k in ('DA10', 'DS10', 'DS20', 'DA20'):
        r = run[k]
        if not r['exists']:
            print('%s: not started' % k)
        elif not r['last']:
            print('%s: started, no full evaluation yet (steps planned %s)' % (k, f'{r["steps"]:,}'))
        else:
            f = r['last']
            print('%s: step %s / %s | ppl %.3f / %.3f / %.3f | recall %+.3f | BPB %.4f | done %s | killed %s' % (
                k, f'{f["step"]:,}', f'{r["steps"]:,}', f['ppl384'], f['ppl1024'], f['ppl2048'], recall_mean(f), bp[k], r['done'], bool(r['killed'])))

    assert finished(run['DA10']) and finished(run['DS10']), 'the 5.13B-token references DA10 / DS10 are incomplete'
    ref = deltas(run['DS10']['last'], run['DA10']['last'])
    print('\nReference at 5.13B tokens: DS10 vs DA10 = %+.2f%% (three-length mean %+.2f%%), recall %+.3f' % ref)

    for k in ('DS20', 'DA20'):
        if run[k]['exists']:
            assert run[k]['steps'] == STEPS, '%s plans %s steps, not the pre-registered %s' % (k, run[k]['steps'], STEPS)
    if run['DS20']['killed']:
        print('\nOVERALL VERDICT: FAIL (DS20 killed by the kill-only gate at step %s)' % run['DS20']['killed'].get('step'))
        return

    if finished(run['DS20']):
        c, b = run['DS20']['last'], run['DS10']['last']
        d = deltas(c, b)
        print('\n=== Readout (not a criterion): data effect on the PKM recipe, DS20 vs DS10 ===')
        print('  ppl %+.2f%% / %+.2f%% / %+.2f%% (mean %+.2f%%) | recall %+.3f | BPB %.4f -> %.4f (%+.2f%%)' % (
            d[0], (c['ppl1024'] / b['ppl1024'] - 1.0) * 100.0, (c['ppl2048'] / b['ppl2048'] - 1.0) * 100.0, d[1], d[2], bp['DS10'], bp['DS20'],
            100.0 * (bp['DS20'] / bp['DS10'] - 1.0)))
        for s in c.get('pkm') or []:
            print('  PKM L%d: active_k %d/%d | ent %.3f/%.3f | max_row %.4f | out/h %.4f' % (
                s['layer'], s['active_k1'], s['active_k2'], s['ent_k1'], s['ent_k2'], s['max_row_share'], s['out_h_rms']))
    if finished(run['DA20']):
        c, b = run['DA20']['last'], run['DA10']['last']
        d = deltas(c, b)
        print('\n=== Readout (not a criterion): data effect on the dense backbone, DA20 vs DA10 ===')
        print('  ppl %+.2f%% (three-length mean %+.2f%%) | BPB %.4f -> %.4f (%+.2f%%)' % (
            d[0], d[1], bp['DA10'], bp['DA20'], 100.0 * (bp['DA20'] / bp['DA10'] - 1.0)))

    print('\n=== Criteria ===')
    if not (finished(run['DS20']) and finished(run['DA20'])):
        print('  PENDING: the paired criterion needs both DS20 and DA20 to finish. No pass/fail is declared.')
        return
    assert not math.isnan(bp['DS20']) and not math.isnan(bp['DA20']), 'BPB output missing for DS20 or DA20'
    cur = deltas(run['DS20']['last'], run['DA20']['last'])
    c1 = (cur[0] <= -LINE_384) and (cur[1] <= -LINE_MEAN)
    gap = cur[0] - ref[0]
    trend = 'UNCHANGED (within +/-%.1f pp)' % BAND if abs(gap) <= BAND else ('KEEPS GROWING' if gap < 0 else 'SHRINKS')
    print('  Paired at 10.26B tokens: DS20 vs DA20 = %+.2f%% (three-length mean %+.2f%%), recall %+.3f' % cur)
    by = {r['step']: r for r in run['DA20']['full']}
    curve = ['%s: %+.2f%%' % (f'{r["step"]:,}', (r['ppl384'] / by[r['step']]['ppl384'] - 1.0) * 100.0)
             for r in run['DS20']['full'] if r['step'] in by]
    if curve:
        print('  DS20 vs DA20 at common full-eval steps (ppl@384): ' + ' | '.join(curve))
    print('  [1] Quality (d384 <= -%.1f%% & mean <= -%.1f%%): %s (d384 %+.2f%%, mean %+.2f%%)' % (
        LINE_384, LINE_MEAN, 'PASS' if c1 else 'FAIL', cur[0], cur[1]))
    print('  [2] Trend vs 5.13B tokens (%+.2f%% -> %+.2f%%, difference %+.2f pp): %s' % (ref[0], cur[0], gap, trend))
    print('\nOVERALL VERDICT: %s' % ('PASS (on-disk capacity still pays at 4x data)' if c1 else 'FAIL'))
    print('  BPB: DA20 %.4f | DS20 %.4f | (5.13B tokens: DA10 %.4f, DS10 %.4f) | MiniCPM5-1B-Base 1.0304' % (
        bp['DA20'], bp['DS20'], bp['DA10'], bp['DS10']))


if __name__ == '__main__':
    main()
