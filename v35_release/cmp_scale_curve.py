# -*- coding: utf-8 -*-
"""cmp_scale_curve.py — SCALE-终局两条新 run 的训练期验证 ppl，与旧 run 按"调度阶段相同、token 翻倍"对齐
GDN：新（320k 步调度）对旧 GDN@160k（160k 步调度）：50% = new@160k/old@80k，75% = new@240k/old@120k，100% = new@320k/old@160k
dms：新（160k 步调度）对旧 dms@80k（80k 步调度）：25% = new@40k/old@20k，50% = new@80k/old@40k，75% = new@120k/old@60k
"""
import json
import math
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def from_log(path, tag):
    new, last = {}, None
    try:
        txt = open(path, encoding='utf-8', errors='replace').read()
    except FileNotFoundError:
        return new
    for line in txt.splitlines():
        m = re.search(tag + r' step\s+(\d+) \|', line)
        if m:
            last = int(m.group(1))
        m = re.search(r'>> val ([0-9.]+) \| ppl ([0-9.]+)', line)
        if m and last is not None:
            new[last] = float(m.group(2))
    return new


def from_json(path, key):
    try:
        lg = json.load(open(path, encoding='utf-8'))['log']
    except FileNotFoundError:
        return {}
    return {r['step']: math.exp(r[key]) for r in lg if key in r}


g_new = from_log('/mnt/e/OpenASH_loom/full_gdn_320k_wsl.log', r'\[gdn\]')
g_old = from_json('/mnt/f/OpenASH2605/full_gdn_160k/train_log.json', 'val')
d_new = from_log('/mnt/e/OpenASH_loom/full_v53dms_160k_wsl.log', r'\[v53dms\]')
d_old = from_json('/mnt/f/OpenASH2605/full_v53dms_80k/train_log.json', 'val_loss')


def pairs(new, old, items, title):
    print(title)
    print('  %-26s %9s %9s | %s' % ('phase-matched pair', 'new', 'old', 'token 翻倍带来的变化'))
    for name, sn, so in items:
        a = '%.2f' % new[sn] if sn in new else '-'
        b = '%.2f' % old[so] if so in old else '-'
        d = '%+.2f%%' % ((new[sn] / old[so] - 1) * 100) if (sn in new and so in old) else '(尚未到)'
        print('  %-26s %9s %9s | %s' % (name, a, b, d))


pairs(g_new, g_old, (('50%  new@160k / old@80k', 160000, 80000),
                     ('75%  new@240k / old@120k', 240000, 120000),
                     ('100% new@320k / old@160k', 320000, 160000)),
      '=== GDN：新 run（320k 调度）对旧 GDN@160k（160k 调度）===')
pairs(d_new, d_old, (('25%  new@40k / old@20k', 40000, 20000),
                     ('50%  new@80k / old@40k', 80000, 40000),
                     ('75%  new@120k / old@60k', 120000, 60000)),
      '=== dms：新 run（160k 调度）对旧 dms@80k（80k 调度）===')
print()
print('新 run 每 20k 步的验证 ppl（GDN 每 80k 步 = 1 epoch；dms 每 40k 步 = 1 epoch）')
print('  GDN: ' + '  '.join('%dk:%.2f' % (s // 1000, g_new[s]) for s in sorted(g_new) if s % 20000 == 0))
print('  dms: ' + '  '.join('%dk:%.2f' % (s // 1000, d_new[s]) for s in sorted(d_new) if s % 20000 == 0))
if g_new:
    print()
    print('GDN@320k 终值（训练期 val）：%.2f' % g_new[max(g_new)])
