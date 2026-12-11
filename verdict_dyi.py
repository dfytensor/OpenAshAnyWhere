# -*- coding: utf-8 -*-
"""verdict_dyi.py — dyi（dy + MEM 键里身份段占一半能量：arch v53dyi，只多一个构造开关；与 dy@80k 同初始权重、同数据顺序）的
预注册判读执行器。判据先于结果成文（REPORT_v35.md「📐 预注册：dyi」，2026-12-11 发射前——早于 dyR 的判读），本脚本只做机械执行。
判据主次：召回是主判据；LM 与长度只作参考项记录。
输入：
  - 三条 run 的 train_log.json（dyi、dy@80k、dyR@80k）与官方四探针 bench（longrange_results_dyi.json）、L=2048 逐位置探针（pos2048_dyi.json）
  - dyR@80k（dy 的复现种子）只用来量 dy 这条线上两个种子之间的召回起伏，作为「改良多少才算超过种子噪声」的尺子
被 40k 守门终止按「未通过（被 40k 守门终止）」记。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
N, N1, N2, K = 'full_v53dyi_80k', 'full_v53dy_80k', 'full_v53dy_s2_80k', 'full_gdn_bs32_160k'
NAME = {N: 'dyi@80k', N1: 'dy@80k（种子 2024）', N2: 'dyR@80k（种子 2025）', K: 'GDN 公平配方@160k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
GAPS = [32, 64, 128, 256, 384]
LAST = [56000, 64000, 72000, 80000]
RES = os.environ.get('DYI_RESULTS', 'v35_release/results/longrange_results_dyi.json')
POS = os.environ.get('DYI_POS2048', 'v35_release/results/pos2048_dyi.json')
ROOT = os.environ.get('DYI_ROOT', '/mnt/e/OpenASH_loom')          # DYI_ROOT 只为干跑测试而设
LINE_LEAD, LINE_WINS, LINE_IMPROVE, LINE_IMPROVE_MIN = 0.10, 4, 0.05, 4
killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, N))


def train_log(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    if not os.path.exists(p):
        return None, None
    j = json.load(open(p, encoding='utf-8'))
    curve = [(int(r['step']), float(r['val_loss'])) for r in j['log'] if 'val_loss' in r]
    return curve, j['log'][-1].get('ms_per_step')


print('候选：%s | 直接父本：%s | 种子噪声的尺子：%s | 召回与 LM 的参照：%s' % (NAME[N], NAME[N1], NAME[N2], NAME[K]))
print('结果文件: %s | %s' % (RES, POS))
cn, ms_n = train_log(N)
c1, ms_1 = train_log(N1)
c2, ms_2 = train_log(N2)
ck, ms_k = train_log(K)
if killed or cn is None or c1 is None or not os.path.exists(RES) or not os.path.exists(POS):
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
    print('%s：%s' % (NAME[N], verdict))
else:
    dn, d1, d2, dk = dict(cn), dict(c1), dict(c2 or []), dict(ck or [])
    R = json.load(open(RES, encoding='utf-8'))
    P = json.load(open(POS, encoding='utf-8'))
    assert K in R['A_len_ppl'] and all(K in R['B_recall'][str(g)] and N1 in R['B_recall'][str(g)] for g in GAPS), \
        'reference rows missing - refuse to pass a verdict'
    have_seed2 = all(N2 in R['B_recall'][str(g)] for g in GAPS)
    ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (N, N1, N2, K) if k in R['A_len_ppl']}
    gain = {k: {g: R['B_recall'][str(g)][k][2] for g in GAPS} for k in (N, N1, N2, K) if k in R['B_recall'][str(GAPS[0])]}

    print()
    print('=== 0. 训练期验证（每 8000 步；L=384 的 val ppl）===')
    print('%7s %12s %12s %12s %12s' % ('step', 'dyi@80k', 'dy@80k', 'dyR@80k', 'dyi 对 dy'))
    for s in sorted(set(dn) | set(d1)):
        a = math.exp(dn[s]) if s in dn else None
        b = math.exp(d1[s]) if s in d1 else None
        c = math.exp(d2[s]) if s in d2 else None
        print('%7d %12s %12s %12s %12s' % (s, '%.3f' % a if a else '-', '%.3f' % b if b else '-', '%.3f' % c if c else '-',
                                          '%+.2f%%' % ((a / b - 1) * 100) if a and b else '-'))
    common = [s for s in dn if s in d1]
    r_lm = sum(math.exp(dn[s] - d1[s]) - 1 for s in common) / len(common)
    last = [s for s in LAST if s in dn and s in d1]
    r_lm_n = sum(math.exp(dn[s] - d1[s]) - 1 for s in last) / len(last)
    print('累计 ms/步（含验证开销）：dyi %s | dy %s | dyR %s | GDN 公平配方 %s' % tuple(('%.0f' % x) if x else '-' for x in (ms_n, ms_1, ms_2, ms_k)))
    print()
    print('=== 1. LM（官方 bench 末点，ppl；参考项）===')
    print('%6s %12s %12s %12s %12s %18s' % ('L', 'dyi@80k', 'dy@80k', 'dyR@80k', 'GDN 公平', 'dyi 对 GDN 公平'))
    rg = {L: ppl[N][i] / ppl[K][i] - 1 for i, L in enumerate(LENGTHS)}
    for i, L in enumerate(LENGTHS):
        print('%6d %12.2f %12.2f %12s %12.2f %17.1f%%' % (L, ppl[N][i], ppl[N1][i], ('%.2f' % ppl[N2][i]) if N2 in ppl else '-', ppl[K][i], rg[L] * 100))
    print('长度（参考项）：dyi 的 max(@1024, @2048) − @384（对 GDN 公平配方）= %+.2f%%' % ((max(rg[1024], rg[2048]) - rg[384]) * 100))
    print()
    print('=== 2. L=2048 逐位置 ppl（留出切片，不重叠窗口；参考项）===')
    for k in (N, N1, N2, K):
        if k in P:
            print('%-22s 整体 %.3f | 位置 0–383 %.3f | 位置 1024–2047 %.3f' % (NAME[k], P[k]['overall'], P[k]['near'], P[k]['far']))
    print()
    print('=== 3. 召回 gain（fresh − repeat CE，越高越好；主判据）===')
    print('%5s | %7s %7s %7s %7s | %12s %12s' % ('gap', 'dyi', 'dy', 'dyR', 'GDN', 'dyi−GDN', 'dyi−dy'))
    for g in GAPS:
        print('%5d | %7.3f %7.3f %7s %7.3f | %+12.3f %+12.3f' % (
            g, gain[N][g], gain[N1][g], ('%.3f' % gain[N2][g]) if have_seed2 else '-', gain[K][g], gain[N][g] - gain[K][g], gain[N][g] - gain[N1][g]))
    lead = [gain[N][g] - gain[K][g] for g in GAPS]
    imp = [gain[N][g] - gain[N1][g] for g in GAPS]
    lead_m, imp_m = sum(lead) / 5, sum(imp) / 5
    lead_w, imp_w = sum(1 for v in lead if v > 0), sum(1 for v in imp if v > 0)
    # the yardstick for "beyond seed noise": how far apart the two seeds of dy are, gap by gap
    noise = sum(abs(gain[N1][g] - gain[N2][g]) for g in GAPS) / 5 if have_seed2 else float('nan')
    # 2026-12-11 更正（只影响显示，不进判据）：这一格原先算的是 gain 的平均，而同一行其它数都是「对 GDN 公平配方的差」
    dy_mean = ((sum(gain[N1][g] - gain[K][g] for g in GAPS) + sum(gain[N2][g] - gain[K][g] for g in GAPS)) / 10 if have_seed2
               else sum(gain[N1][g] - gain[K][g] for g in GAPS) / 5)
    print('对 GDN 公平配方的五个 gap 均值：dyi %+.3f（领先 %d/5）| dy %+.3f | dyR %s | dy 两种子平均（对 GDN）%s' % (
        lead_m, lead_w, sum(gain[N1][g] - gain[K][g] for g in GAPS) / 5,
        ('%+.3f' % (sum(gain[N2][g] - gain[K][g] for g in GAPS) / 5)) if have_seed2 else '-', '%+.3f' % dy_mean))
    print('dyi 对 dy（同初始权重、同数据顺序，只差一个开关）：五个 gap 均值 %+.3f（领先 %d/5，最差 %+.3f）' % (imp_m, imp_w, min(imp)))
    print('种子噪声的尺子：dy 与 dyR 逐 gap 召回差的绝对值的均值 %.3f' % noise)
    print('参考项：dyi 对 dy@80k 的训练期 LM——十个验证点均值 %+.2f%%（%d 个点），最后四点 %+.2f%%' % (r_lm * 100, len(common), r_lm_n * 100))
    print()
    print('=== 预注册判读（机械执行）===')
    c_lead = lead_m >= LINE_LEAD and lead_w >= LINE_WINS
    line_imp = max(LINE_IMPROVE, noise)
    c_imp = imp_m >= line_imp and imp_w >= LINE_IMPROVE_MIN
    print('判据 1 召回领先（主判据）：dyi 对 GDN 公平配方，五个 gap 的 gain 差均值 %+.3f（需 ≥ +%.2f）| 领先 %d/5（需 ≥ %d）→ %s' % (
        lead_m, LINE_LEAD, lead_w, LINE_WINS, '成立' if c_lead else '不成立'))
    print('判据 2 改良（主判据）：dyi 对 dy@80k 的五个 gap 均值 %+.3f（需 ≥ max(+%.2f, 种子噪声 %.3f) = %+.3f）| 领先 %d/5（需 ≥ %d）→ %s' % (
        imp_m, LINE_IMPROVE, noise, line_imp, imp_w, LINE_IMPROVE_MIN, '成立' if c_imp else '不成立'))
    if c_lead and c_imp:
        verdict = '成立：MEM 键里身份段占一半能量提高了 dy 的召回（超过种子噪声）'
    elif c_lead:
        verdict = '不劣但未改良：dyi 的召回领先还在，但相对 dy 的提高没有超过种子噪声'
    else:
        verdict = '未通过：召回受损'
print()
print('VERDICT: ' + verdict)
