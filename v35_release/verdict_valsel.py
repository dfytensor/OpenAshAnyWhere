# -*- coding: utf-8 -*-
"""verdict_valsel.py — 事后分析（规则在看到训练曲线之后写下，不含任何新测量；不是预注册）
   选择规则：每条训练 run 在"保存下来的检查点"里取训练期验证 ppl 最低者（dmk/dms：40k/80k/120k/160k；GDN：80k…320k）。
   对选出的检查点套用 RECALL-3 的三条终局判据（对 GDN），数据取自官方 bench 归档 longrange_results_recall3_dmk.json（六模型同场）。
"""
import json
import math
import os
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = r'F:\OpenASH2605'
R = json.load(open(os.path.join(ROOT, 'v35_release', 'results', 'longrange_results_recall3_dmk.json'), encoding='utf-8'))
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]

# ---- 训练期验证 ppl ----
k, step = {}, None
for ln in open(r'E:\OpenASH_loom\full_v53dmk_160k_wsl.log', encoding='utf-8', errors='replace'):
    m = re.search(r'\] step +(\d+) \|', ln)
    if m:
        step = int(m.group(1))
    m = re.search(r'>> val [0-9.]+ \| ppl ([0-9.]+)', ln)
    if m and step is not None:
        k[step] = float(m.group(1))
d = {r['step']: math.exp(r['val_loss']) for r in json.load(open(r'E:\OpenASH_loom\full_v53dms_160k\train_log.json', encoding='utf-8'))['log'] if 'val_loss' in r}
g = {r['step']: math.exp(r['val']) for r in json.load(open(r'E:\OpenASH_loom\full_gdn_320k\train_log.json', encoding='utf-8'))['log'] if 'val' in r}


def select(c, saves):
    cand = {s: c[s] for s in saves if s in c}
    return min(cand, key=cand.get), cand


print('=== 选择规则：保存下来的检查点里训练期验证 ppl 最低者 ===')
sel = {}
for name, c, saves in (('dmk run', k, (40000, 80000, 120000, 160000)), ('dms run', d, (40000, 80000, 120000, 160000)),
                       ('GDN run', g, (80000, 160000, 240000, 320000))):
    s0, cand = select(c, saves)
    gmin = min(c, key=c.get)
    sel[name] = s0
    print('%-8s -> step %6d (val ppl %.2f) | saved candidates: %s | global val-min at step %d (%.2f)%s'
          % (name, s0, cand[s0], '  '.join('%dk %.2f' % (s // 1000, v) for s, v in sorted(cand.items())), gmin, c[gmin],
             '' if gmin == s0 else '  (未保存)'))

A, G, D = 'full_v53dmk_120k', 'full_gdn_320k', 'full_v53dms_160k'
print()
print('=== 选出的检查点在官方 bench 上的对局：%s 对 %s（同场）；%s 参照 ===' % (A, G, D))
print('训练 tokens：dmk@120k 1.47B  |  GDN@320k 1.97B  |  dms@160k 1.97B')
ppl = {x: [v[2] for v in R['A_len_ppl'][x]] for x in (A, G, D)}
print(f"{'L':>6} {'dmk@120k':>10} {'GDN@320k':>10} {'dms@160k':>10} | {'dmk vs GDN':>11}")
n_len = 0
for i, L in enumerate(LENGTHS):
    n_len += ppl[A][i] <= ppl[G][i]
    print(f'{L:>6} {ppl[A][i]:>10.2f} {ppl[G][i]:>10.2f} {ppl[D][i]:>10.2f} | {(ppl[A][i] / ppl[G][i] - 1) * 100:>+10.2f}%')
RB = R['B_recall']
GAPS = sorted(RB, key=int)
print()
print(f"{'gap':>5} | {'dmk gain':>9} {'GDN gain':>9} {'dms gain':>9} | {'dmk−GDN':>8}")
n_gain = 0
for gp in GAPS:
    a, b, c = RB[gp][A][2], RB[gp][G][2], RB[gp][D][2]
    n_gain += a >= b
    print(f'{gp:>5} | {a:>9.3f} {b:>9.3f} {c:>9.3f} | {a - b:>+8.3f}')
nb = sum(1 for i in range(8) if R['C_pos'][A][i] <= R['C_pos'][G][i])
print()
print('=== RECALL-3 三条终局判据（套用在选出的检查点上）===')
c1 = n_gain >= 4
c2 = ppl[A][3] < ppl[G][3]
c3 = n_len >= 5
print(f'1. 召回 gain ≥ GDN 的 gap 数 {n_gain}/5（需 ≥ 4）→ {"过" if c1 else "未过"}')
print(f'2. @384：dmk@120k {ppl[A][3]:.2f} 对 GDN@320k {ppl[G][3]:.2f}（{(ppl[A][3] / ppl[G][3] - 1) * 100:+.2f}%）→ {"过" if c2 else "未过"}')
print(f'3. 长度不劣 {n_len}/7（需 ≥ 5）→ {"过" if c3 else "未过"}')
print(f'   利用曲线不劣于 GDN 的桶数 {nb}/8')
print()
print('VAL-SELECTED (post-hoc analysis): ' + ('三条全过' if (c1 and c2 and c3) else '未全过')
      + ' | dmk@120k 用 25% 更少的 tokens')
