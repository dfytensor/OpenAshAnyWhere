# -*- coding: utf-8 -*-
"""verdict_gm4_extra.py — GM-4 预注册（REPORT_v35.md「📐 预注册：GM-4」）里 verdict_fair.py 没有覆盖的那部分的机械执行。
    ① 召回为主的判读：判据只有一条——召回领先（对 GDN 公平配方的五个 gap 的 gain 差均值 ≥ +0.10，且 ≥ 4/5 个 gap 领先）。
       LM 与长长度按预注册列为参考项；verdict_fair.py 原来的三条判读原样打印在 verdict_gm4.out，不回改。
    ② 事先写下的改良读法（相对 GM-3 两种子；不是判据）：gm4 的召回差均值 − 0.117 ≥ +0.03 → 「比 GM-3 好」；≤ −0.03 → 「比 GM-3 差」；
       其间 → 「与 GM-3 持平」。GM-3 两种子的行取同场 bench（BENCH_KEYS 里的 full_gdnm3_160k / full_gdnm3_s2_160k），并与归档数字核对。
    ③ 结局映射（预注册）。被 40k 守门终止 / 无结果 → 如实打印，退出码 1。阈值、常数与映射都写死在本文件里，早于任何结果。"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
C, K = 'full_gdnm4_160k', 'full_gdn_bs32_160k'
GM3, GM3R = 'full_gdnm3_160k', 'full_gdnm3_s2_160k'
REFS = (GM3, GM3R)
GM3_MEAN = 0.117                    # 预注册写死：GM-3 / GM-3R 两种子对 GDN 公平配方的召回差均值 (0.146 + 0.087) / 2
ARCHIVED = {GM3: ('v35_release/results/longrange_results_gm3.json', 0.146),
            GM3R: ('v35_release/results/longrange_results_gm3s.json', 0.087)}
LINE_MEAN, LINE_WINS, LINE_IMPROVE = 0.10, 4, 0.03
ROOT = os.environ.get('FAIR_ROOT', '/mnt/e/OpenASH_loom')
RES = os.environ.get('FAIR_RESULTS', 'v35_release/results/longrange_results_gm4.json')
POS = os.environ.get('FAIR_POS2048', 'v35_release/results/pos2048_gm4.json')
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
LABEL = {C: 'gm4@160k', GM3: 'GM-3@160k', GM3R: 'GM-3R@160k', K: 'GDN 公平配方'}
print('GM-4：gm4@160k（arch gdnm4 = gdnm3 + MEM 键里身份段的能量占比 0.35；种子 2024）| 判据与参照：%s' % LABEL[K])
print('结果文件: %s | %s' % (RES, POS))


def reading(x):
    return '比 GM-3 好' if x >= LINE_IMPROVE else ('比 GM-3 差' if x <= -LINE_IMPROVE else '与 GM-3 持平')


def ms_per_step(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    return json.load(open(p, encoding='utf-8'))['log'][-1].get('ms_per_step') if os.path.exists(p) else None


def f(v):
    return '%10.2f' % v if v is not None else '%10s' % '-'


def fp(v):
    return '%+9.3f' % v if v is not None else '%9s' % '-'


def pad(s_, w=14):
    """中文按两列宽补齐（标签对齐用）。"""
    n = sum(2 if ord(ch) > 0x2E80 else 1 for ch in s_)
    return s_ + ' ' * max(0, w - n)


killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, C))
if killed or not os.path.exists(RES) or not os.path.exists(POS):
    print()
    print('VERDICT(GM-4): ' + ('未通过（被 40k 守门终止）' if killed else '未通过（无结果）'))
    sys.exit(1)

R = json.load(open(RES, encoding='utf-8'))
P = json.load(open(POS, encoding='utf-8'))
RB = R['B_recall']
gaps = sorted(int(g) for g in RB)
assert all(K in RB[str(g)] and C in RB[str(g)] for g in gaps), 'the gm4 row or the GDN row is missing - refuse to pass a verdict'


def has(k_):
    return all(k_ in RB[str(g)] for g in gaps)


def gain(k_, g):
    return RB[str(g)][k_][2]


def mean_diff(k_, src=None):
    src = RB if src is None else src
    gs = sorted(int(g) for g in src)
    return sum(src[str(g)][k_][2] - src[str(g)][K][2] for g in gs) / len(gs)


d4 = {g: gain(C, g) - gain(K, g) for g in gaps}
mean4 = sum(d4.values()) / len(gaps)
wins = sum(1 for g in gaps if d4[g] > 0)
mref = {k_: mean_diff(k_) for k_ in REFS if has(k_)}
mg = {k_: (sum(gain(k_, g) for g in gaps) / len(gaps)) if (k_ in (C, K) or has(k_)) else None for k_ in (C,) + REFS + (K,)}

print()
print('=== 1. 召回 gain（fresh − repeat CE，越高越好）与对 GDN 公平配方的差 ===')
print('%5s | %10s %10s %10s %10s | %9s %9s %9s' % ('gap', 'gm4', 'GM-3', 'GM-3R', 'GDN 公平', 'gm4−GDN', 'GM3−GDN', 'GM3R−GDN'))
for g in gaps:
    d = {k_: (gain(k_, g) - gain(K, g)) if (k_ == C or has(k_)) else None for k_ in (C,) + REFS}
    print('%5d | %s %s %s %s | %s %s %s' % (
        g, f(gain(C, g)), f(gain(GM3, g)) if has(GM3) else f(None), f(gain(GM3R, g)) if has(GM3R) else f(None), f(gain(K, g)),
        fp(d[C]), fp(d[GM3]), fp(d[GM3R])))
print('%5s | %s %s %s %s | %s %s %s' % ('均值', f(mg[C]), f(mg[GM3]), f(mg[GM3R]), f(mg[K]), fp(mean4), fp(mref.get(GM3)), fp(mref.get(GM3R))))
for k_ in REFS:
    if k_ in mref:
        same = abs(mref[k_] - ARCHIVED[k_][1]) < 0.005
        line = '   %s 对 GDN 公平配方：%+.3f（归档 %+.3f；%s）' % (
            LABEL[k_], mref[k_], ARCHIVED[k_][1], '同一把尺子' if same else '!! 与归档数字不一致，先查 bench 再读')
        if os.path.exists(ARCHIVED[k_][0]):
            ma = mean_diff(k_, json.load(open(ARCHIVED[k_][0], encoding='utf-8'))['B_recall'])
            line += ' | 归档文件重算 %+.6f，同场 %+.6f，相差 %.2e' % (ma, mref[k_], abs(ma - mref[k_]))
        print(line)

print()
print('=== 预注册判读（机械执行；召回为主）===')
c1 = mean4 >= LINE_MEAN and wins >= LINE_WINS
print('判据 1 召回领先：五个 gap 的 gain 差均值 %+.3f（需 ≥ +%.2f）| 领先的 gap %d/5（需 ≥ %d）| 最差 %+.3f → %s' % (
    mean4, LINE_MEAN, wins, LINE_WINS, min(d4.values()), '成立' if c1 else '不成立'))
x = mean4 - GM3_MEAN
rd = reading(x)
print('改良读法（相对 GM-3 两种子的均值 %.3f；不是判据）：%+.3f − %.3f = %+.3f（≥ +%.2f 比 GM-3 好；≤ −%.2f 比 GM-3 差；其间持平）→ %s' % (
    GM3_MEAN, mean4, GM3_MEAN, x, LINE_IMPROVE, LINE_IMPROVE, rd))
if not c1:
    v = '未通过：召回领先丢失'
elif rd == '比 GM-3 好':
    v = '成立：0.35 优于 0.5（GM 线的候选换成 gm4）'
elif rd == '与 GM-3 持平':
    v = '成立但未改良：0.5 与 0.35 持平'
else:
    v = '成立但更差：0.5 优于 0.35'
print('结局映射：%s' % v)

print()
print('=== 参考项（不是判据，如实记录）===')
AP = R.get('A_len_ppl', {})
if C in AP and K in AP:
    pc, pk = [z[2] for z in AP[C]], [z[2] for z in AP[K]]
    print('官方 bench ppl（%s）' % ' / '.join(str(L) for L in LENGTHS[:len(pc)]))
    print('   %s %s' % (pad(LABEL[C]), ' / '.join('%.2f' % q for q in pc)))
    print('   %s %s' % (pad(LABEL[K]), ' / '.join('%.2f' % q for q in pk)))
    for k_ in (C,) + REFS:
        if k_ in AP:
            print('   %s 对 GDN 公平配方：%s' % (pad(LABEL[k_]), ' | '.join(
                '@%d %+.1f%%' % (L, (AP[k_][i][2] / pk[i] - 1) * 100) for i, L in enumerate(LENGTHS) if i < len(pk) and i < len(AP[k_]))))
for k_ in (C,) + REFS + (K,):
    if k_ in P:
        print('L=2048 逐位置 %s 整体 %.3f | 位置 0–383 %.3f | 位置 1024–2047 %.3f' % (
            pad(LABEL[k_]), P[k_]['overall'], P[k_]['near'], P[k_]['far']))
print('累计 ms/步（含验证开销；各次训练所处的机器状态不同，不可细比）：' + ' | '.join(
    '%s %s' % (LABEL[k_], ('%.0f' % ms_per_step(k_)) if ms_per_step(k_) else '-') for k_ in (C,) + REFS + (K,)))
print()
print('VERDICT(GM-4): ' + v)
