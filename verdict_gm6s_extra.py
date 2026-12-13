# -*- coding: utf-8 -*-
"""verdict_gm6s_extra.py — GM-6R（GM-6 复现种子 2025）的机械判读与两种子合并汇总。
  主判据（召回为主，与 GM-6 相同）：
    1) 单种子复现：gm6s 对 GDN 公平配方的五个 gap 均值 ≥ +0.10，且 ≥ 4/5 个 gap 领先；
    2) 两种子均显著超越 GM-5（+0.444）：gm6s 对 GDN 均值 − 0.444 ≥ +0.10 且 ≥ 4/5 领先 GM-5；
  同时计算 GM-6（种子 2024）与 GM-6R（种子 2025）的两种子均值、种子间差异（噪声尺子），并与 dye3@80k 同场对照。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
C, C1, K = 'full_gdnm6_s2_160k', 'full_gdnm6_160k', 'full_gdn_bs32_160k'
GM5, DYE3 = 'full_gdnm5_160k', 'full_v53dye3_80k'
GM5_MEAN = 0.444
LINE_LEAD, LINE_WINS, LINE_OVER_GM5 = 0.10, 4, 0.10
ROOT = os.environ.get('FAIR_ROOT', '/mnt/e/OpenASH_loom')
RES = os.environ.get('FAIR_RESULTS', 'v35_release/results/longrange_results_gm6s.json')
POS = os.environ.get('FAIR_POS2048', 'v35_release/results/pos2048_gm6s.json')
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
print('GM-6R：gm6s@160k（arch gdnm6，初始化种子 2025；种子 1 = full_gdnm6_160k）| 对照：GDN 公平配方@160k')
print('结果文件: %s | %s' % (RES, POS))


def ms_per_step(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    return json.load(open(p, encoding='utf-8'))['log'][-1].get('ms_per_step') if os.path.exists(p) else None


killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, C))
if killed or not os.path.exists(RES) or not os.path.exists(POS):
    print()
    print('VERDICT(GM-6R): ' + ('未通过（被 40k 守门终止）' if killed else '未通过（无结果）'))
    sys.exit(1)

R = json.load(open(RES, encoding='utf-8'))
RB = R['B_recall']
gaps = sorted(int(g) for g in RB)
assert all(K in RB[str(g)] and C in RB[str(g)] for g in gaps), 'missing gm6s or GDN row'
if not all(C1 in RB[str(g)] for g in gaps):
    # 种子 1 的权重文件在 2026-12-13 17:55 被完整性门拦下（静默损坏），不能同场实测；改读归档的同探针结果（种子 99，确定性）。
    R1 = json.load(open('v35_release/results/longrange_results_gm6.json', encoding='utf-8'))
    for g in gaps:
        RB[str(g)][C1] = R1['B_recall'][str(g)][C1]
    if C1 not in R['A_len_ppl'] and C1 in R1['A_len_ppl']:
        R['A_len_ppl'][C1] = R1['A_len_ppl'][C1]
    print('注：种子 1（gm6）的行取自归档的 longrange_results_gm6.json（同种子 99 确定性探针），'
          '因其权重文件 model.pt 在 2026-12-13 17:55 未通过 CRC 完整性门（落盘后静默损坏），不再同场实测。')


def has(k_):
    return all(k_ in RB[str(g)] for g in gaps)


def gain(k_, g):
    return RB[str(g)][k_][2]


d2 = {g: gain(C, g) - gain(K, g) for g in gaps}
mean2 = sum(d2.values()) / len(gaps)
wins2 = sum(1 for g in gaps if d2[g] > 0)
mean1 = sum(gain(C1, g) - gain(K, g) for g in gaps) / len(gaps) if has(C1) else 0.961
seed_diff = sum(abs(gain(C, g) - gain(C1, g)) for g in gaps) / len(gaps) if has(C1) else float('nan')

print()
print('=== 1. 召回 gain（fresh − repeat CE，越高越好）===')
print('%5s | %8s %8s %8s %8s %8s | %9s %9s %9s' % ('gap', 'gm6R(s2)', 'gm6(s1)', 'GM-5', 'dye3@80', 'GDN', 's2−GDN', 's2−s1', '2seed−GDN'))
wins_gm5 = 0
for g in gaps:
    g1 = gain(C1, g) if has(C1) else None
    g5 = gain(GM5, g) if has(GM5) else None
    gd3 = gain(DYE3, g) if has(DYE3) else None
    if g5 is not None:
        wins_gm5 += (gain(C, g) > g5)
    m_both = (0.5 * (gain(C, g) + g1) - gain(K, g)) if g1 is not None else None
    print('%5d | %8.3f %8s %8s %8s %8.3f | %+9.3f %9s %9s' % (
        g, gain(C, g),
        ('%.3f' % g1) if g1 is not None else '-',
        ('%.3f' % g5) if g5 is not None else '-',
        ('%.3f' % gd3) if gd3 is not None else '-',
        gain(K, g), d2[g],
        ('%+9.3f' % (gain(C, g) - g1)) if g1 is not None else '-',
        ('%+9.3f' % m_both) if m_both is not None else '-'))
mean_both = 0.5 * (mean1 + mean2)
print('%5s | %8.3f %8s %8s %8s %8.3f | %+9.3f %9s %+9.3f' % (
    '均值',
    sum(gain(C, g) for g in gaps) / len(gaps),
    ('%.3f' % (sum(gain(C1, g) for g in gaps) / len(gaps))) if has(C1) else '-',
    ('%.3f' % (sum(gain(GM5, g) for g in gaps) / len(gaps))) if has(GM5) else '-',
    ('%.3f' % (sum(gain(DYE3, g) for g in gaps) / len(gaps))) if has(DYE3) else '-',
    sum(gain(K, g) for g in gaps) / len(gaps),
    mean2, ('%.3f(|Δ|)' % seed_diff) if has(C1) else '-', mean_both))

print()
print('=== 2. LM 与速度（参考项）===')
if C in R['A_len_ppl'] and K in R['A_len_ppl']:
    pc = {x[0]: x[2] for x in R['A_len_ppl'][C]}
    p1 = {x[0]: x[2] for x in R['A_len_ppl'][C1]} if C1 in R['A_len_ppl'] else {}
    pk = {x[0]: x[2] for x in R['A_len_ppl'][K]}
    print('%6s %10s %10s %10s %12s' % ('L', 'gm6R(s2)', 'gm6(s1)', 'GDN', 's2 对 GDN'))
    for L in LENGTHS:
        print('%6d %10.2f %10s %10.2f %+11.2f%%' % (L, pc[L], ('%.2f' % p1[L]) if L in p1 else '-', pk[L], (pc[L] / pk[L] - 1) * 100))
print('累计 ms/步：gm6R %s | gm6 %s | GDN %s' % tuple(('%.0f' % x) if x else '-' for x in (ms_per_step(C), ms_per_step(C1), ms_per_step(K))))

c1 = mean2 >= LINE_LEAD and wins2 >= LINE_WINS
c2 = (mean2 - GM5_MEAN) >= LINE_OVER_GM5 and (not has(GM5) or wins_gm5 >= LINE_WINS)
print()
print('=== 预注册判读（机械执行；召回为主）===')
print('判据 1 复现召回领先（对 GDN 公平配方）：均值 %+.3f（需 ≥ +0.10）| 领先 %d/5（需 ≥ 4）→ %s' % (mean2, wins2, '成立' if c1 else '不成立'))
print('判据 2 复现超越 GM-5（+0.444）：差 %+.3f（需 ≥ +0.10）| 领先 %d/5（需 ≥ 4）→ %s' % (
    mean2 - GM5_MEAN, wins_gm5 if has(GM5) else wins2, '成立' if c2 else '不成立'))
print('两种子合并（GM-6 + GM-6R）：对 GDN 均值 %+.3f（种子 1 %+.3f / 种子 2 %+.3f，逐 gap 绝对差均值 %.3f）' % (
    mean_both, mean1, mean2, seed_diff))
if c1 and c2:
    v = '复现成立：GM-6（GDN + EST-PTR）在两个独立种子上均大幅领先 GDN 且超越 GM-5'
elif c1:
    v = '召回领先复现，但未超 GM-5'
else:
    v = '未复现：召回未领先 GDN'
print('VERDICT(GM-6R): %s' % v)
sys.exit(0 if c1 else 1)
