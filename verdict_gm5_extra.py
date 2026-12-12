# -*- coding: utf-8 -*-
"""verdict_gm5_extra.py — GM-5 预注册（REPORT_v35.md「📐 预注册：GM-5」）的机械判读执行器（召回为主 + 相对 GM-3 两种子与 dye2 的参照对比）。
  主判据（召回为主）：
    1) 召回领先（对 GDN 公平配方）：五个 gap 均值 ≥ +0.10，且 ≥ 4/5 个 gap 领先。
    2) 超越 GM-3（对 GM-3 两种子均值 +0.117）：五个 gap 均值 − 0.117 ≥ +0.10，且 ≥ 4/5 个 gap 领先 GM-3 两种子平均。
  参考项（不是主判据，同时记录 verdict_fair.py 的 LM/长长度三判据）：LM（七长度对 GDN）、长长度、L=2048 逐位置、对 dye2@80k 的召回差、ms/步。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
C, K = 'full_gdnm5_160k', 'full_gdn_bs32_160k'
GM3, GM3R, DYE2 = 'full_gdnm3_160k', 'full_gdnm3_s2_160k', 'full_v53dye2_80k'
GM3_MEAN = 0.117
LINE_LEAD, LINE_WINS, LINE_OVER_GM3 = 0.10, 4, 0.10
ROOT = os.environ.get('FAIR_ROOT', '/mnt/e/OpenASH_loom')
RES = os.environ.get('FAIR_RESULTS', 'v35_release/results/longrange_results_gm5.json')
POS = os.environ.get('FAIR_POS2048', 'v35_release/results/pos2048_gm5.json')
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
print('GM-5：gm5@160k（arch gdnm5 = GDN 主干 + 带精确标签校验双头 EST 2g+3g，无线性 MEM 旁路；种子 2024）| 对照：GDN 公平配方@160k')
print('结果文件: %s | %s' % (RES, POS))


def ms_per_step(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    return json.load(open(p, encoding='utf-8'))['log'][-1].get('ms_per_step') if os.path.exists(p) else None


killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, C))
if killed or not os.path.exists(RES) or not os.path.exists(POS):
    print()
    print('VERDICT(GM-5): ' + ('未通过（被 40k 守门终止）' if killed else '未通过（无结果）'))
    sys.exit(1)

R = json.load(open(RES, encoding='utf-8'))
P = json.load(open(POS, encoding='utf-8'))
RB = R['B_recall']
gaps = sorted(int(g) for g in RB)
assert all(K in RB[str(g)] and C in RB[str(g)] for g in gaps), 'missing gm5 or GDN row'


def has(k_):
    return all(k_ in RB[str(g)] for g in gaps)


def gain(k_, g):
    return RB[str(g)][k_][2]


d_gdn = {g: gain(C, g) - gain(K, g) for g in gaps}
mean_gdn = sum(d_gdn.values()) / len(gaps)
wins_gdn = sum(1 for g in gaps if d_gdn[g] > 0)

print()
print('=== 1. 召回 gain（fresh − repeat CE，越高越好）===')
print('%5s | %8s %8s %8s %8s %8s | %9s %9s %9s' % ('gap', 'gm5', 'GM-3', 'GM-3R', 'dye2@80', 'GDN', 'gm5−GDN', 'gm5−GM3m', 'gm5−dye2'))
wins_gm3 = 0
diffs_gm3, diffs_dye2 = [], []
for g in gaps:
    gm3m = 0.5 * (gain(GM3, g) + gain(GM3R, g)) if (has(GM3) and has(GM3R)) else None
    dg3 = (gain(C, g) - gm3m) if gm3m is not None else None
    dd2 = (gain(C, g) - gain(DYE2, g)) if has(DYE2) else None
    if dg3 is not None:
        diffs_gm3.append(dg3)
        wins_gm3 += dg3 > 0
    if dd2 is not None:
        diffs_dye2.append(dd2)
    print('%5d | %8.3f %8s %8s %8s %8.3f | %+9.3f %9s %9s' % (
        g, gain(C, g),
        ('%.3f' % gain(GM3, g)) if has(GM3) else '-',
        ('%.3f' % gain(GM3R, g)) if has(GM3R) else '-',
        ('%.3f' % gain(DYE2, g)) if has(DYE2) else '-',
        gain(K, g), d_gdn[g],
        ('%+9.3f' % dg3) if dg3 is not None else '-',
        ('%+9.3f' % dd2) if dd2 is not None else '-'))
mean_gm3 = sum(diffs_gm3) / len(diffs_gm3) if diffs_gm3 else (mean_gdn - GM3_MEAN)
mean_dye2 = sum(diffs_dye2) / len(diffs_dye2) if diffs_dye2 else None
print('%5s | %8.3f %8s %8s %8s %8.3f | %+9.3f %+9.3f %9s' % (
    '均值',
    sum(gain(C, g) for g in gaps) / len(gaps),
    ('%.3f' % (sum(gain(GM3, g) for g in gaps) / len(gaps))) if has(GM3) else '-',
    ('%.3f' % (sum(gain(GM3R, g) for g in gaps) / len(gaps))) if has(GM3R) else '-',
    ('%.3f' % (sum(gain(DYE2, g) for g in gaps) / len(gaps))) if has(DYE2) else '-',
    sum(gain(K, g) for g in gaps) / len(gaps),
    mean_gdn, mean_gm3, ('%+9.3f' % mean_dye2) if mean_dye2 is not None else '-'))

print()
print('=== 2. LM 与速度（参考项）===')
if C in R['A_len_ppl'] and K in R['A_len_ppl']:
    pc = {x[0]: x[2] for x in R['A_len_ppl'][C]}
    pk = {x[0]: x[2] for x in R['A_len_ppl'][K]}
    p3 = {x[0]: x[2] for x in R['A_len_ppl'][GM3]} if GM3 in R['A_len_ppl'] else {}
    print('%6s %10s %10s %10s %12s' % ('L', 'gm5', 'GM-3', 'GDN', 'gm5 对 GDN'))
    for L in LENGTHS:
        print('%6d %10.2f %10s %10.2f %+11.2f%%' % (L, pc[L], ('%.2f' % p3[L]) if L in p3 else '-', pk[L], (pc[L] / pk[L] - 1) * 100))
print('累计 ms/步：gm5 %s | GM-3 %s | GDN %s' % tuple(('%.0f' % x) if x else '-' for x in (ms_per_step(C), ms_per_step(GM3), ms_per_step(K))))

c1 = mean_gdn >= LINE_LEAD and wins_gdn >= LINE_WINS
c2 = (mean_gdn - GM3_MEAN) >= LINE_OVER_GM3 and (not diffs_gm3 or wins_gm3 >= LINE_WINS)
print()
print('=== 预注册判读（机械执行；召回为主）===')
print('判据 1 召回领先（对 GDN 公平配方）：均值 %+.3f（需 ≥ +0.10）| 领先 %d/5（需 ≥ 4）→ %s' % (mean_gdn, wins_gdn, '成立' if c1 else '不成立'))
print('判据 2 超越 GM-3（对 GM-3 两种子均值 +0.117）：差 %+.3f（需 ≥ +0.10）| 领先 %d/5（需 ≥ 4）→ %s' % (
    mean_gdn - GM3_MEAN, wins_gm3 if diffs_gm3 else wins_gdn, '成立' if c2 else '不成立'))
if c1 and c2:
    v = '成立：GM-5（GDN + 带标签双头 EST）召回大幅领先 GDN 且明确超越 GM-3'
elif c1:
    v = '成立但未超越 GM-3'
else:
    v = '未通过：召回未领先 GDN'
print('VERDICT(GM-5): %s' % v)
sys.exit(0 if c1 else 1)
