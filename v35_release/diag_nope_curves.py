# -*- coding: utf-8 -*-
"""diag_nope_curves.py — NOPE-1 判读后的核对（只读，CPU，约 20 秒）：
   新数值路径下重训的 dmk（full_v53dmk_80k_g3）在 bench 上比旧档 dmk@80k（默认数值路径）差 3–5%。
   把两条 run 的训练期验证曲线（每 8000 步）与训练 loss（每 100 步）逐同步数排在一起，看它们是从哪一步开始分开的；
   同时列出同协议下其它变体在 40k / 80k 的验证 ppl 作为离散度的参照。不占 GPU。"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
RUNS = [  # 名称, train_log.json
    ('dmk 旧数值', '/mnt/e/OpenASH_loom/full_v53dmk_80k/train_log.json'),
    ('dmk_g3 新数值', '/mnt/e/OpenASH_loom/full_v53dmk_80k_g3/train_log.json'),
    ('dmn 新数值', '/mnt/e/OpenASH_loom/full_v53dmn_80k/train_log.json'),
    ('dms 旧数值', '/mnt/f/OpenASH2605/full_v53dms_80k/train_log.json'),
    ('dsk 旧数值', '/mnt/e/OpenASH_loom/full_v53dsk_80k/train_log.json'),
]
data = {}
for name, p in RUNS:
    if not os.path.exists(p):
        print('missing:', p)
        continue
    r = json.load(open(p, encoding='utf-8'))
    lg = r['log']
    val = {e['step']: math.exp(e['val_loss']) for e in lg if 'val_loss' in e}
    tr = {e['step']: e['loss'] for e in lg if 'step' in e}
    data[name] = (val, tr, r)
    print('%-14s params %s | val_at_init %s | steps logged %d | val points %d | fused_adam %s | span_seed %s | arch %s' % (
        name, r.get('params'), r.get('val_at_init'), len(tr), len(val), r.get('optim_hparams', {}).get('fused_adam'),
        r.get('span_seed'), r.get('arch')))
print()
print('=== 训练期验证 ppl（每 8000 步；括号内为对「dmk 旧数值」同同步数的相对变化）===')
names = [n for n, _ in RUNS if n in data]
steps = sorted(set().union(*[set(data[n][0]) for n in names]))
print('%7s | %s' % ('step', ' | '.join('%14s' % n for n in names)))
base = data['dmk 旧数值'][0] if 'dmk 旧数值' in data else {}
for s in steps:
    row = '%7d |' % s
    for n in names:
        v = data[n][0].get(s)
        b = base.get(s)
        cell = '%14s' % ('%.3f' % v if v is not None else '-')
        if v is not None and b is not None and n != 'dmk 旧数值':
            cell = '%6.3f(%+5.1f%%)' % (v, (v / b - 1) * 100)
        row += ' ' + cell.rjust(14) + ' |'
    print(row)
print()
print('=== 训练 loss（每 100 步记录；三条约 440 个共同记录点）===')
a = data['dmk 旧数值'][1] if 'dmk 旧数值' in data else {}
b = data['dmk_g3 新数值'][1] if 'dmk_g3 新数值' in data else {}
common = sorted(set(a) & set(b))
for lo, hi in ((1, 1000), (1001, 5000), (5001, 20000), (20001, 40000), (40001, 60000), (60001, 80000)):
    pts = [s for s in common if lo <= s <= hi]
    if not pts:
        continue
    d = [a[s] - b[s] for s in pts]                        # 正 = 新数值的 loss 更低
    print('  步 %6d–%6d：%3d 个点 | 旧 − 新 的均值 %+.4f | 新数值更低的点 %3d / %3d | 前 5 个点 %s' % (
        lo, hi, len(pts), sum(d) / len(d), sum(1 for x in d if x > 0), len(pts),
        ' '.join('%+.3f' % x for x in d[:5])))
print()
print('=== 同步数处两条 run 的训练 loss 相对差（|Δ|/loss）的分位数 ===')
rel = sorted(abs(a[s] - b[s]) / a[s] for s in common if s >= 100)
print('  中位数 %.2e | 90 分位 %.2e | 最大 %.2e' % (rel[len(rel) // 2], rel[int(len(rel) * 0.9)], rel[-1]))
print('DIAG NOPE CURVES DONE')
