# -*- coding: utf-8 -*-
"""cmp_gdn_curve.py — 新 GDN（320k 步调度）与旧 GDN@160k（160k 步调度）的验证 ppl，按"调度阶段相同、token 翻倍"对齐
new@160k（50%）对 old@80k（50%）；new@240k（75%）对 old@120k（75%）；new@320k（100%）对 old@160k（100%）
"""
import json
import math
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
log = open('/mnt/e/OpenASH_loom/full_gdn_320k_wsl.log', encoding='utf-8', errors='replace').read()
new, last = {}, None
for line in log.splitlines():
    m = re.search(r'\[gdn\] step\s+(\d+) \|', line)
    if m:
        last = int(m.group(1))
    m = re.search(r'>> val ([0-9.]+) \| ppl ([0-9.]+)', line)
    if m and last is not None:
        new[last] = float(m.group(2))
old = {r['step']: math.exp(r['val']) for r in json.load(
    open('/mnt/f/OpenASH2605/full_gdn_160k/train_log.json', encoding='utf-8'))['log'] if 'val' in r}
print('new run val steps: %d points, last at step %d | old run val steps: %s' % (
    len(new), max(new) if new else 0, sorted(old)[:3] + ['...'] + sorted(old)[-2:]))
print()
print('%-22s %10s %10s | %s' % ('phase-matched pair', 'new', 'old', 'token 翻倍带来的变化'))
for phase, sn, so in (('50%  new@160k/old@80k', 160000, 80000), ('75%  new@240k/old@120k', 240000, 120000),
                      ('100% new@320k/old@160k', 320000, 160000)):
    if sn in new and so in old:
        print('%-22s %10.2f %10.2f | %+.2f%%' % (phase, new[sn], old[so], (new[sn] / old[so] - 1) * 100))
    else:
        print('%-22s %10s %10s | (尚未到)' % (phase, ('%.2f' % new[sn]) if sn in new else '-', '%.2f' % old[so] if so in old else '-'))
print()
print('new run, every 20k steps (epoch multiples of 0.25):')
print('  ' + '  '.join('%dk:%.2f' % (s // 1000, new[s]) for s in sorted(new) if s % 20000 == 0))
