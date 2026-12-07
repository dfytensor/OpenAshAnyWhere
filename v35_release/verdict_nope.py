# -*- coding: utf-8 -*-
"""verdict_nope.py — NOPE-1（dmk 去掉输入端位置嵌入：dmn@80k 对 dmk@80k，同数值路径同 span 同种子）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：NOPE-1」，2026-12-07 发射前），本脚本只做机械执行。
输入：官方四探针 bench（v35_release/results/longrange_results_nope_dmn.json）与 L=2048 逐位置探针
（v35_release/results/pos2048_nope_dmn.json）。参照行：dmk@80k 旧数值路径（full_v53dmk_80k）与 GDN@160k，只记录。
被 40k 守门终止按「未通过（被 40k 守门终止）」记。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
N, K, K0, G = 'full_v53dmn_80k', 'full_v53dmk_80k_g3', 'full_v53dmk_80k', 'full_gdn_160k'
NAME = {N: 'dmn@80k', K: 'dmk@80k', K0: 'dmk@80k(旧数值)', G: 'GDN@160k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = os.environ.get('NOPE_RESULTS', 'v35_release/results/longrange_results_nope_dmn.json')
POS = os.environ.get('NOPE_POS2048', 'v35_release/results/pos2048_nope_dmn.json')
R = json.load(open(RES, encoding='utf-8'))
P = json.load(open(POS, encoding='utf-8'))
killed = os.path.exists('/mnt/e/OpenASH_loom/%s/KILLED_40k' % N)
GAPS = sorted(int(g) for g in R['B_recall'])
assert K in R['A_len_ppl'] and all(K in R['B_recall'][str(g)] for g in GAPS), 'comparator row missing - refuse to pass a verdict'
present = N in R['A_len_ppl'] and N in P and all(N in R['B_recall'][str(g)] for g in GAPS)
print('结果文件: %s | %s' % (RES, POS))

if not present:
    print('%s：无 bench 结果（%s）→ 按未通过处理' % (NAME[N], '被 40k 守门终止' if killed else '未跑完'))
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
else:
    ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (N, K, K0, G) if k in R['A_len_ppl']}
    RB = R['B_recall']
    gn = {g: RB[str(g)][N][2] for g in GAPS}
    gk = {g: RB[str(g)][K][2] for g in GAPS}
    gg = {g: RB[str(g)][G][2] for g in GAPS}
    r = {L: ppl[N][i] / ppl[K][i] - 1 for i, L in enumerate(LENGTHS)}
    bn, bk = P[N]['buckets'], P[K]['buckets']
    far_better = sum(1 for i in range(6, 16) if bn[i] < bk[i])        # 桶 6–15 = 位置 768–2047，共 10 桶
    near_better = sum(1 for i in range(0, 3) if bn[i] < bk[i])        # 桶 0–2 = 位置 0–383
    print()
    print('=== LM（官方 bench，ppl；括号内为 dmn 对 dmk@80k 的相对变化，负 = 更好）===')
    print('%6s %18s %10s %14s %10s' % ('L', 'dmn@80k', 'dmk@80k', 'dmk@80k(旧)', 'GDN@160k'))
    for i, L in enumerate(LENGTHS):
        print('%6d %10.2f(%+5.1f%%) %10.2f %14s %10.2f' % (
            L, ppl[N][i], r[L] * 100, ppl[K][i], ('%.2f' % ppl[K0][i]) if K0 in ppl else '-', ppl[G][i]))
    print()
    print('=== L=2048 逐位置 ppl（留出切片，不重叠窗口）===')
    print('整体：dmn %.3f | dmk %.3f（%+.2f%%）' % (P[N]['overall'], P[K]['overall'], (P[N]['overall'] / P[K]['overall'] - 1) * 100))
    print('位置 0–383：dmn %.3f | dmk %.3f（%+.2f%%）' % (P[N]['near'], P[K]['near'], (P[N]['near'] / P[K]['near'] - 1) * 100))
    print('位置 1024–2047：dmn %.3f | dmk %.3f（%+.2f%%）' % (P[N]['far'], P[K]['far'], (P[N]['far'] / P[K]['far'] - 1) * 100))
    print('逐桶 CE（每 128 个位置；dmn 更低的桶用 * 标出）：')
    print('  位置   ' + ' '.join('%7d' % (i * 128) for i in range(16)))
    print('  dmn    ' + ' '.join('%7.3f' % b for b in bn))
    print('  dmk    ' + ' '.join('%7.3f' % b for b in bk))
    print('         ' + ' '.join('      *' if bn[i] < bk[i] else '       ' for i in range(16)))
    print('远端桶（768–2047）dmn 更低：%d/10；近端桶（0–383）dmn 更低：%d/3' % (far_better, near_better))
    print()
    print('=== 召回 gain（fresh − repeat CE，越高越好）===')
    print('%5s | %6s %6s %6s | %8s %8s' % ('gap', 'dmn', 'dmk', 'GDN', 'dmn−dmk', 'dmn−GDN'))
    for g in GAPS:
        print('%5d | %6.2f %6.2f %6.2f | %+8.2f %+8.2f' % (g, gn[g], gk[g], gg[g], gn[g] - gk[g], gn[g] - gg[g]))
    dmean = sum(gn[g] - gk[g] for g in GAPS) / len(GAPS)
    dmin = min(gn[g] - gk[g] for g in GAPS)
    print()
    print('=== 预注册判读（机械执行）===')
    c1 = r[2048] <= -0.005 and r[1024] <= 0.0 and far_better >= 8
    c2 = all(r[L] <= 0.005 for L in (64, 128, 256, 384))
    c3 = dmean >= -0.10 and dmin > -0.20
    print('判据 1 长长度改善：@2048 %+.2f%%（需 ≤ −0.50%%）| @1024 %+.2f%%（需 ≤ 0）| 远端桶 dmn 更低 %d/10（需 ≥ 8）→ %s' % (
        r[2048] * 100, r[1024] * 100, far_better, '成立' if c1 else '不成立'))
    print('判据 2 训练长度内不付代价：@64 %+.2f%% | @128 %+.2f%% | @256 %+.2f%% | @384 %+.2f%%（各需 ≤ +0.50%%）→ %s' % (
        r[64] * 100, r[128] * 100, r[256] * 100, r[384] * 100, '成立' if c2 else '不成立'))
    print('判据 3 召回不塌：五个 gap 的 gain 差均值 %+.3f（需 ≥ −0.10）| 最差 %+.3f（需 > −0.20）→ %s' % (
        dmean, dmin, '成立' if c3 else '不成立'))
    if c1 and c2 and c3:
        verdict = '成立：去掉位置嵌入改善长长度且不付短长度代价'
    elif c1 and not c2:
        verdict = '权衡点：长长度改善，但训练长度内有代价'
    elif not c1:
        verdict = '未通过：长长度没有可检出的改善'
    else:
        verdict = '未通过：长长度改善但召回受损'
print()
print('VERDICT: ' + verdict)
