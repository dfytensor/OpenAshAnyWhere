# -*- coding: utf-8 -*-
"""verdict_sm2.py — SM-2（侧记忆升级：dy + 侧记忆 4 头 × 256，对照 dy@80k 与只缩 FFN 的对照臂）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：SM-2」，2026-12-10 发射前），本脚本只做机械执行。
三条 run 同配方（bs32 × 80k 步、span 种子 23、同数据顺序、同数值路径 TF3 配置）：
  dw = v53dw（侧记忆 6 × 256，专家隐层 1408，104,994,557）   zd = v53zd（侧记忆不动，专家隐层 1408，95,163,357）
  dy = dy@80k（侧记忆 4 × 96，专家隐层 1856，105,494,237；LEAN-2 训好的那一档）
R1 = dw 对 dy，R2 = dw 对 zd（内存本身的效应），R3 = zd 对 dy（FFN 缩小的代价）；都是最后四个验证点（56k–80k）ppl 比值的几何均值。
对照臂按预注册只在 dw 没有比 dy 好 ≥ 2% 时才跑；没跑时判据 1 按「蕴含推定」记（R1 ≤ −2% 时内存效应通常也 ≤ −2%，
除非对照臂自己比 dy 还好——这一点没法在没有对照臂时排除，如实标注）。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.environ.get('SM_ROOT', '/mnt/e/OpenASH_loom')
DZ, ZC, DY, GF = 'full_v53dw_80k', 'full_v53zd_80k', 'full_v53dy_80k', 'full_gdn_bs32_160k'
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
LAST = [56000, 64000, 72000, 80000]
RES = os.environ.get('SM_RESULTS', 'v35_release/results/longrange_results_sm2.json')
POS = os.environ.get('SM_POS2048', 'v35_release/results/pos2048_sm2.json')
LINE_MEM, LINE_ADOPT, LINE_REC = -0.02, -0.02, -0.10
killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, DZ))


def curve(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    if not os.path.exists(p):
        return None
    j = json.load(open(p, encoding='utf-8'))
    return {int(r['step']): float(r['val_loss']) for r in j['log'] if 'val_loss' in r}


def ratio(a, b, steps=LAST):
    return math.exp(sum(a[s] - b[s] for s in steps if s in a and s in b) / len([s for s in steps if s in a and s in b])) - 1


cdz, czc, cdy = curve(DZ), curve(ZC), curve(DY)
print('结果文件: %s | %s' % (RES, POS))
if killed or cdz is None or cdy is None or not os.path.exists(RES):
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
    print('dw：%s' % verdict)
else:
    R = json.load(open(RES, encoding='utf-8'))
    r1 = ratio(cdz, cdy)
    print('=== 0. 训练期验证 ppl（每 8000 步；同配方、同数据顺序、同数值路径）===')
    print('%7s | %10s %10s %10s | %9s %s' % ('step', 'dw', 'zd', 'dy@80k', 'dw−dy', 'dw−zd'))
    for s in sorted(set(cdz) & set(cdy)):
        a, b = math.exp(cdz[s]), math.exp(cdy[s])
        c = math.exp(czc[s]) if czc and s in czc else float('nan')
        print('%7d | %10.3f %10.3f %10.3f | %+8.2f%% %s' % (s, a, c, b, (a / b - 1) * 100, ('%+7.2f%%' % ((a / c - 1) * 100)) if c == c else '    -'))
    r3 = ratio(czc, cdy) if czc else float('nan')
    print('   最后四个验证点（56k/64k/72k/80k）ppl 比值的几何均值：R1 dw 对 dy %+.2f%% | R3 zd 对 dy（FFN 缩小的代价）%s' % (
        r1 * 100, ('%+.2f%%' % (r3 * 100)) if r3 == r3 else '（对照臂未跑）'))
    print()
    print('=== 1. 官方 bench（末点，ppl）===')
    ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (DZ, ZC, DY, GF) if k in R['A_len_ppl']}
    print('%6s | %10s | %10s | %10s | %12s' % ('L', 'dw', 'zd', 'dy@80k', 'GDN 公平配方'))
    for i, L in enumerate(LENGTHS):
        print('%6d | %10s | %10s | %10s | %12s' % (
            L, ('%.2f' % ppl[DZ][i]) if DZ in ppl else '-', ('%.2f' % ppl[ZC][i]) if ZC in ppl else '-',
            ('%.2f' % ppl[DY][i]) if DY in ppl else '-', ('%.2f' % ppl[GF][i]) if GF in ppl else '-'))
    if DZ in ppl and DY in ppl:
        print('dw 对 dy@80k：' + ' | '.join('@%d %+.1f%%' % (L, (ppl[DZ][i] / ppl[DY][i] - 1) * 100) for i, L in enumerate(LENGTHS)))
        if GF in ppl:
            print('dw 对 GDN 公平配方：' + ' | '.join('@%d %+.1f%%' % (L, (ppl[DZ][i] / ppl[GF][i] - 1) * 100) for i, L in enumerate(LENGTHS)))
    print()
    print('=== 2. 召回 gain（fresh − repeat CE，越高越好）===')
    GAPS = sorted(int(g) for g in R['B_recall'])
    gn = {g: R['B_recall'][str(g)][DZ][2] for g in GAPS}
    gy = {g: R['B_recall'][str(g)][DY][2] for g in GAPS}
    print('%5s | %8s %8s %8s | %8s' % ('gap', 'dw', 'zd', 'dy@80k', 'dw−dy'))
    for g in GAPS:
        print('%5d | %8.2f %8s %8.2f | %+8.2f' % (
            g, gn[g], ('%.2f' % R['B_recall'][str(g)][ZC][2]) if ZC in R['B_recall'][str(g)] else '-', gy[g], gn[g] - gy[g]))
    dmean = sum(gn[g] - gy[g] for g in GAPS) / len(GAPS)
    print('   dw 对 dy@80k 的召回差均值 %+.3f' % dmean)
    print()
    print('=== 预注册判读（机械执行）===')
    if czc:
        r2 = ratio(cdz, czc)
        c1 = r2 <= LINE_MEM
        print('判据 1 内存效应（dw 对 zd）：R2 %+.2f%%（需 ≤ −2.00%%）→ %s' % (r2 * 100, '成立' if c1 else '不成立'))
    else:
        c1 = r1 <= LINE_ADOPT
        print('判据 1 内存效应（dw 对 zd）：对照臂按预注册没有跑（dw 已比 dy 好 ≥ 2%%）→ 按「蕴含推定」%s' % ('成立' if c1 else '不成立'))
    c2 = r1 <= LINE_ADOPT
    c3 = dmean >= LINE_REC
    print('判据 2 真改善（dw 对 dy@80k）：R1 %+.2f%%（需 ≤ −2.00%%）→ %s' % (r1 * 100, '成立' if c2 else '不成立'))
    print('判据 3 召回不塌（dw 对 dy@80k）：均值差 %+.3f（需 ≥ −0.10）→ %s' % (dmean, '成立' if c3 else '不成立'))
    if c1 and c2 and c3:
        verdict = '成立：更小的侧记忆升级换来真的 LM 改善，且不付召回代价'
    elif not c1:
        verdict = '未通过：内容记忆不是瓶颈（dw 没有比只缩 FFN 的对照臂好到 2%）'
    elif not c2:
        verdict = '内存有效，但 FFN 的代价吃掉了收益（dw 没有比 dy 好）'
    else:
        verdict = 'LM 改善但召回受损'
print()
print('VERDICT: ' + verdict)
