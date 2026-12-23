# -*- coding: utf-8 -*-
"""verdict_lr.py — UFW-LR 学习率筛选的机械判读（按 REPORT_v35.md「预注册：UFW-LR」；不事后改尺子）。
用法：python verdict_lr.py
三臂同数据顺序、同种子、同步数（104,088 步 = 1.28B token），只差峰值学习率。判据：某个更高的学习率，终点 ppl@384 比参照臂
（3e-4）低 >= 2.0%，才采用；两个都过线取更好的那个；都没过线就继续用 3e-4。"""
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = '/mnt/e/OpenASH_loom'
ARMS = [('ufw_lr3e4', '3e-4', True), ('ufw_lr6e4', '6e-4', False), ('ufw_lr1e3', '1e-3', False)]
LINE, STEPS = 2.0, 104088


def load(name):
    p = os.path.join(R, name, 'log.jsonl')
    if not os.path.exists(p):
        return {'steps': 0, 'last': None, 'done': False, 'killed': False}
    recs = [json.loads(l_) for l_ in open(p, encoding='utf-8') if l_.strip()]
    data = next((r for r in recs if r.get('msg') == 'data'), {})
    full = [r for r in recs if r.get('full')]
    return {'steps': data.get('steps', 0), 'last': full[-1] if full else None, 'done': any(r.get('msg') == 'done' for r in recs),
            'killed': any(r.get('msg') == 'KILLED_BY_GATE' for r in recs)}


def bpb(name):
    p = os.path.join(R, name + '_bpb.out')
    if not os.path.exists(p):
        return float('nan')
    m = re.search(r'BPB ([\d.]+)', next((l_ for l_ in open(p, encoding='utf-8').read().splitlines() if l_.startswith(name + ' (')), ''))
    return float(m.group(1)) if m else float('nan')


res = {}
for name, lr, _ in ARMS:
    r = res[lr] = load(name)
    if r['last']:
        print('%-10s (%s): step %s / %s | ppl %.3f / %.3f / %.3f | BPB %.4f | finished %s | killed %s' % (
            name, lr, format(r['last']['step'], ','), format(r['steps'], ','), r['last']['ppl384'], r['last']['ppl1024'], r['last']['ppl2048'],
            bpb(name), r['done'], r['killed']))
    else:
        print('%-10s (%s): not started' % (name, lr))
print()
if not all(res[l]['last'] and res[l]['done'] and res[l]['steps'] == STEPS and not res[l]['killed'] for _, l, _ in ARMS):
    print('PENDING: all three arms must finish %s steps.' % format(STEPS, ','))
    sys.exit(0)
ref = res['3e-4']['last']
best, best_d = None, 0.0
for name, lr, is_ref in ARMS:
    if is_ref:
        continue
    c = res[lr]['last']
    d = (c['ppl384'] / ref['ppl384'] - 1.0) * 100.0
    dm = sum((c[k] / ref[k] - 1.0) * 100.0 for k in ('ppl384', 'ppl1024', 'ppl2048')) / 3.0
    print('%s vs 3e-4: ppl@384 %+.2f%% (three-length mean %+.2f%%) | BPB %.4f vs %.4f' % (lr, d, dm, bpb(name), bpb('ufw_lr3e4')))
    if d <= -LINE and (best is None or d < best_d):
        best, best_d = lr, d
print()
print('OVERALL: %s' % ('ADOPT %s (%+.2f%% vs 3e-4 at 1.28B tokens)' % (best, best_d) if best
                       else 'KEEP 3e-4 (no higher learning rate beat it by %.1f%%)' % LINE))
