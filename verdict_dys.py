# -*- coding: utf-8 -*-
"""verdict_dys.py — dyR（dy 的复现种子：同一个 v53dy，初始化种子 2025，数据顺序不变；对 dy@80k 与 GDN 公平配方）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：dyR」，发射前），本脚本只做机械执行。
判据主次按用户 2026-12-11 的口径：召回是主判据；LM 与长度只作参考项记录，不参与判定。
输入：
  - 三条 run 的 train_log.json（E:\\OpenASH_loom\\<key>\\train_log.json）：训练期每 8000 步在 L=384 上的验证损失
  - 官方四探针 bench（v35_release/results/longrange_results_dys.json）与 L=2048 逐位置探针（pos2048_dys.json）
被 40k 守门终止按「未通过（被 40k 守门终止）」记。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
N, N1, K, G = 'full_v53dy_s2_80k', 'full_v53dy_80k', 'full_gdn_bs32_160k', 'full_v53dmn_80k'
NAME = {N: 'dyR@80k（种子 2025）', N1: 'dy@80k（种子 2024）', K: 'GDN 公平配方@160k', G: 'dmn@80k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
GAPS = [32, 64, 128, 256, 384]
LAST = [56000, 64000, 72000, 80000]          # 参考项「最后四个验证点」
RES = os.environ.get('DYS_RESULTS', 'v35_release/results/longrange_results_dys.json')
POS = os.environ.get('DYS_POS2048', 'v35_release/results/pos2048_dys.json')
ROOT = os.environ.get('DYS_ROOT', '/mnt/e/OpenASH_loom')          # DYS_ROOT 只为干跑测试而设
LINE_REC_MEAN, LINE_REC_WINS, LINE_TWO_SEEDS = 0.10, 4, 0.20
killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, N))


def train_log(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    if not os.path.exists(p):
        return None, None
    j = json.load(open(p, encoding='utf-8'))
    curve = [(int(r['step']), float(r['val_loss'])) for r in j['log'] if 'val_loss' in r]
    return curve, j['log'][-1].get('ms_per_step')


print('候选：%s | 复现对象：%s | 召回与 LM 的参照：%s' % (NAME[N], NAME[N1], NAME[K]))
print('结果文件: %s | %s' % (RES, POS))
cn, ms_n = train_log(N)
c1_, ms_1 = train_log(N1)
ck, ms_k = train_log(K)
if killed or cn is None or c1_ is None or not os.path.exists(RES) or not os.path.exists(POS):
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
    print('%s：%s' % (NAME[N], verdict))
else:
    dn, d1, dk = dict(cn), dict(c1_), dict(ck)
    R = json.load(open(RES, encoding='utf-8'))
    P = json.load(open(POS, encoding='utf-8'))
    assert K in R['A_len_ppl'] and all(K in R['B_recall'][str(g)] and N1 in R['B_recall'][str(g)] for g in GAPS), \
        'reference rows missing - refuse to pass a verdict'
    ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (N, N1, K, G) if k in R['A_len_ppl']}
    gain = {k: {g: R['B_recall'][str(g)][k][2] for g in GAPS} for k in (N, N1, K)}

    print()
    print('=== 0. 训练期验证（每 8000 步；L=384 的 val ppl）===')
    print('%7s %16s %16s %18s' % ('step', 'dyR@80k', 'dy@80k', 'dyR 对 dy'))
    for s in sorted(set(dn) | set(d1)):
        a = math.exp(dn[s]) if s in dn else None
        b = math.exp(d1[s]) if s in d1 else None
        print('%7d %16s %16s %18s' % (s, '%.3f' % a if a else '-', '%.3f' % b if b else '-',
                                      '%+.2f%%' % ((a / b - 1) * 100) if a and b else '-'))
    common = [s for s in dn if s in d1]
    r_lm = sum(math.exp(dn[s] - d1[s]) - 1 for s in common) / len(common)
    last = [s for s in LAST if s in dn and s in d1]
    r_lm_n = sum(math.exp(dn[s] - d1[s]) - 1 for s in last) / len(last)
    print('累计 ms/步（含验证开销）：dyR %s | dy %s | GDN 公平配方 %s' % tuple(('%.0f' % x) if x else '-' for x in (ms_n, ms_1, ms_k)))
    print()
    print('=== 1. LM（官方 bench 末点，ppl；参考项）===')
    print('%6s %16s %16s %18s %18s' % ('L', 'dyR@80k', 'dy@80k', 'dyR 对 GDN 公平', 'dy 对 GDN 公平'))
    rg_n = {L: ppl[N][i] / ppl[K][i] - 1 for i, L in enumerate(LENGTHS)}
    rg_1 = {L: ppl[N1][i] / ppl[K][i] - 1 for i, L in enumerate(LENGTHS)}
    for i, L in enumerate(LENGTHS):
        print('%6d %16.2f %16.2f %17.1f%% %17.1f%%' % (L, ppl[N][i], ppl[N1][i], rg_n[L] * 100, rg_1[L] * 100))
    far_n = max(rg_n[1024], rg_n[2048]) - rg_n[384]
    print('长度（参考项）：dyR 的 max(@1024, @2048) − @384（对 GDN 公平配方）= %+.2f%%（dy 是 %+.2f%%）' % (
        far_n * 100, (max(rg_1[1024], rg_1[2048]) - rg_1[384]) * 100))
    print()
    print('=== 2. L=2048 逐位置 ppl（留出切片，不重叠窗口；参考项）===')
    for k in (N, N1, K):
        if k in P:
            print('%-22s 整体 %.3f | 位置 0–383 %.3f | 位置 1024–2047 %.3f' % (NAME[k], P[k]['overall'], P[k]['near'], P[k]['far']))
    print()
    print('=== 3. 召回 gain（fresh − repeat CE，越高越好；主判据）===')
    print('%5s | %7s %7s %7s | %12s %12s' % ('gap', 'dyR', 'dy', 'GDN', 'dyR−GDN', 'dy−GDN'))
    for g in GAPS:
        print('%5d | %7.3f %7.3f %7.3f | %+12.3f %+12.3f' % (g, gain[N][g], gain[N1][g], gain[K][g],
                                                           gain[N][g] - gain[K][g], gain[N1][g] - gain[K][g]))
    d_n = [gain[N][g] - gain[K][g] for g in GAPS]
    d_1 = [gain[N1][g] - gain[K][g] for g in GAPS]
    mean_n, mean_1 = sum(d_n) / len(GAPS), sum(d_1) / len(GAPS)
    wins = sum(1 for d in d_n if d > 0)
    two = (mean_n + mean_1) / 2
    print('对 GDN 公平配方的五个 gap 均值：dyR %+.3f（领先 %d/5，最差 %+.3f）| dy %+.3f（领先 %d/5）| 两种子平均 %+.3f' % (
        mean_n, wins, min(d_n), mean_1, sum(1 for d in d_1 if d > 0), two))
    print('参考项：dyR 对 dy@80k 的训练期 LM——十个验证点均值 %+.2f%%（%d 个点），最后四点 %+.2f%%' % (r_lm * 100, len(common), r_lm_n * 100))
    print()
    print('=== 预注册判读（机械执行）===')
    c_rec = mean_n >= LINE_REC_MEAN and wins >= LINE_REC_WINS
    print('判据 1 召回领先（主判据）：dyR 对 GDN 公平配方，五个 gap 的 gain 差均值 %+.3f（需 ≥ +%.2f）| 领先 %d/5（需 ≥ %d）→ %s' % (
        mean_n, LINE_REC_MEAN, wins, LINE_REC_WINS, '成立' if c_rec else '不成立'))
    lo = min(mean_n, mean_1)
    if two >= LINE_TWO_SEEDS and lo > 0:
        merged = 'dy 的召回领先在两个种子上成立，量级 +0.2 以上'
    elif two >= LINE_REC_MEAN and lo > 0:
        merged = 'dy 的召回领先成立，但第二个种子明显更小：结论按两种子均值报'
    else:
        merged = '未复现：dy 的召回领先不稳'
    print('事先写下的合并读法（两个种子一起看，不是判据）：平均 %+.3f，较小的一个 %+.3f → %s' % (two, lo, merged))
    if c_rec:
        verdict = '复现成立：dy 的召回领先在第二个种子上成立——' + merged
    else:
        verdict = '未复现：dy 的召回领先不稳——' + merged
print()
print('VERDICT: ' + verdict)
