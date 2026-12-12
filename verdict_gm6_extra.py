# -*- coding: utf-8 -*-
"""verdict_gm6_extra.py — GM-6 预注册（REPORT_v35.md「📐 预注册：GM-6」）的机械判读执行器。
  主判据（召回为主）：
    1) 召回领先（对 GDN 公平配方）：五个 gap 均值 ≥ +0.10，且 ≥ 4/5 个 gap 领先。
    2) 超越 GM-5（对 GM-5 +0.444）：五个 gap 均值 − 0.444 ≥ +0.10，且 ≥ 4/5 个 gap 领先 GM-5。
  参照对比：同场比较 GDN 公平配方、GM-5、GM-3、dye2@80k（+0.935）、LM 七长度与 ms/步。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
C, K = 'full_gdnm6_160k', 'full_gdn_bs32_160k'
GM5, GM3, DYE2 = 'full_gdnm5_160k', 'full_gdnm3_160k', 'full_v53dye2_80k'
GM5_MEAN = 0.444
LINE_LEAD, LINE_WINS, LINE_OVER_GM5 = 0.10, 4, 0.10
ROOT = os.environ.get('FAIR_ROOT', '/mnt/e/OpenASH_loom')
RES = os.environ.get('FAIR_RESULTS', 'v35_release/results/longrange_results_gm6.json')
POS = os.environ.get('FAIR_POS2048', 'v35_release/results/pos2048_gm6.json')
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
print('GM-6：gm6@160k（arch gdnm6 = 纯 GDN 主干 + 输出端 EST-PTR 直通词表指针；种子 2024）| 对照：GDN 公平配方@160k')
print('结果文件: %s | %s' % (RES, POS))


def ms_per_step(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    return json.load(open(p, encoding='utf-8'))['log'][-1].get('ms_per_step') if os.path.exists(p) else None


killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, C))
if killed or not os.path.exists(RES) or not os.path.exists(POS):
    print()
    print('VERDICT(GM-6): ' + ('未通过（被 40k 守门终止）' if killed else '未通过（无结果）'))
    sys.exit(1)

R = json.load(open(RES, encoding='utf-8'))
RB = R['B_recall']
gaps = sorted(int(g) for g in RB)
assert all(K in RB[str(g)] and C in RB[str(g)] for g in gaps), 'missing gm6 or GDN row'


def has(k_):
    return all(k_ in RB[str(g)] for g in gaps)


def gain(k_, g):
    return RB[str(g)][k_][2]


d_gdn = {g: gain(C, g) - gain(K, g) for g in gaps}
mean_gdn = sum(d_gdn.values()) / len(gaps)
wins_gdn = sum(1 for g in gaps if d_gdn[g] > 0)

print()
print('=== 1. 召回 gain（fresh − repeat CE，越高越好）===')
print('%5s | %8s %8s %8s %8s %8s | %9s %9s %9s' % ('gap', 'gm6', 'GM-5', 'GM-3', 'dye2@80', 'GDN', 'gm6−GDN', 'gm6−GM5', 'gm6−dye2'))
wins_gm5 = 0
diffs_gm5, diffs_dye2 = [], []
for g in gaps:
    dg5 = (gain(C, g) - gain(GM5, g)) if has(GM5) else None
    dd2 = (gain(C, g) - gain(DYE2, g)) if has(DYE2) else None
    if dg5 is not None:
        diffs_gm5.append(dg5)
        wins_gm5 += dg5 > 0
    if dd2 is not None:
        diffs_dye2.append(dd2)
    print('%5d | %8.3f %8s %8s %8s %8.3f | %+9.3f %9s %9s' % (
        g, gain(C, g),
        ('%.3f' % gain(GM5, g)) if has(GM5) else '-',
        ('%.3f' % gain(GM3, g)) if has(GM3) else '-',
        ('%.3f' % gain(DYE2, g)) if has(DYE2) else '-',
        gain(K, g), d_gdn[g],
        ('%+9.3f' % dg5) if dg5 is not None else '-',
        ('%+9.3f' % dd2) if dd2 is not None else '-'))
mean_gm5 = sum(diffs_gm5) / len(diffs_gm5) if diffs_gm5 else (mean_gdn - GM5_MEAN)
mean_dye2 = sum(diffs_dye2) / len(diffs_dye2) if diffs_dye2 else None
print('%5s | %8.3f %8s %8s %8s %8.3f | %+9.3f %+9.3f %9s' % (
    '均值',
    sum(gain(C, g) for g in gaps) / len(gaps),
    ('%.3f' % (sum(gain(GM5, g) for g in gaps) / len(gaps))) if has(GM5) else '-',
    ('%.3f' % (sum(gain(GM3, g) for g in gaps) / len(gaps))) if has(GM3) else '-',
    ('%.3f' % (sum(gain(DYE2, g) for g in gaps) / len(gaps))) if has(DYE2) else '-',
    sum(gain(K, g) for g in gaps) / len(gaps),
    mean_gdn, mean_gm5, ('%+9.3f' % mean_dye2) if mean_dye2 is not None else '-'))

print()
print('=== 2. LM 与速度（参考项）===')
if C in R['A_len_ppl'] and K in R['A_len_ppl']:
    pc = {x[0]: x[2] for x in R['A_len_ppl'][C]}
    pk = {x[0]: x[2] for x in R['A_len_ppl'][K]}
    p5 = {x[0]: x[2] for x in R['A_len_ppl'][GM5]} if GM5 in R['A_len_ppl'] else {}
    print('%6s %10s %10s %10s %12s' % ('L', 'gm6', 'GM-5', 'GDN', 'gm6 对 GDN'))
    for L in LENGTHS:
        print('%6d %10.2f %10s %10.2f %+11.2f%%' % (L, pc[L], ('%.2f' % p5[L]) if L in p5 else '-', pk[L], (pc[L] / pk[L] - 1) * 100))
print('累计 ms/步：gm6 %s | GM-5 %s | GDN %s' % tuple(('%.0f' % x) if x else '-' for x in (ms_per_step(C), ms_per_step(GM5), ms_per_step(K))))

c1 = mean_gdn >= LINE_LEAD and wins_gdn >= LINE_WINS
c2 = (mean_gdn - GM5_MEAN) >= LINE_OVER_GM5 and (not diffs_gm5 or wins_gm5 >= LINE_WINS)
print()
print('=== 预注册判读（机械执行；召回为主）===')
print('判据 1 召回领先（对 GDN 公平配方）：均值 %+.3f（需 ≥ +0.10）| 领先 %d/5（需 ≥ 4）→ %s' % (mean_gdn, wins_gdn, '成立' if c1 else '不成立'))
print('判据 2 超越 GM-5（对 GM-5 +0.444）：差 %+.3f（需 ≥ +0.10）| 领先 %d/5（需 ≥ 4）→ %s' % (
    mean_gdn - GM5_MEAN, wins_gm5 if diffs_gm5 else wins_gdn, '成立' if c2 else '不成立'))
if c1 and c2:
    v = '成立：GM-6（GDN + EST-PTR）召回大幅领先 GDN 且明确超越 GM-5'
elif c1:
    v = '成立但未超越 GM-5'
else:
    v = '未通过：召回未领先 GDN'
print('VERDICT(GM-6): %s' % v)
sys.exit(0 if c1 else 1)
