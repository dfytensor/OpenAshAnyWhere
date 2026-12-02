# -*- coding: utf-8 -*-
"""verdict_recall4.py — RECALL-4 筛选（合并移位写入 dsb@80k = 侧记忆移位 + MEM 头移位）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：RECALL-4 筛选」，2026-12-03 发射前），本脚本只做机械执行。
对照：dmk@80k（内部主对照，RECALL-2 的胜者）、dms@80k、GDN@160k（等 token 对手）。被 40k 守门终止按"未通过"记。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
SB, MK, D, G = 'full_v53dsb_80k', 'full_v53dmk_80k', 'full_v53dms_80k', 'full_gdn_160k'
NAME = {SB: 'dsb@80k', MK: 'dmk@80k', D: 'dms@80k', G: 'GDN@160k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = os.environ.get('RECALL4_RESULTS', 'v35_release/results/longrange_results_recall4_dsb.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
killed = os.path.exists(f'/mnt/e/OpenASH_loom/{SB}/KILLED_40k')
need = [MK, D, G]                      # 参照行必须齐；dsb 缺行按"未通过（无结果）"处理
missing = [k for k in need if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks keys %s - refuse to pass a verdict' % (RES, missing))
present = SB in R['A_len_ppl']
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in list((MK, D, G)) + ([SB] if present else [])}
RB = R['B_recall']
GAPS = sorted(int(g) for g in RB)
print(f'结果文件: {RES}')
if not present:
    print(f'{NAME[SB]}：无 bench 结果（{"被 40k 守门终止" if killed else "未跑完"}）→ 按未通过处理')


def gains(k):
    return {g: RB[str(g)][k][2] for g in GAPS}


gm, gd, gg = gains(MK), gains(D), gains(G)
if present:
    gs = gains(SB)
    print()
    print('=== LM（ppl；dsb 列括号内为对 dmk@80k 的相对变化，正 = 更差）===')
    print(f"{'L':>6} {'dsb@80k':>15} {'dmk@80k':>9} {'dms@80k':>9} {'GDN@160k':>9}")
    for i, L in enumerate(LENGTHS):
        print(f'{L:>6} {ppl[SB][i]:>7.2f}({(ppl[SB][i] / ppl[MK][i] - 1) * 100:+5.1f}%) {ppl[MK][i]:>9.2f} {ppl[D][i]:>9.2f} {ppl[G][i]:>9.2f}')
    print()
    print('=== 召回 gain（fresh − repeat CE，越高越好）===')
    print(f"{'gap':>5} | {'dsb':>6} {'dmk':>6} {'dms':>6} {'GDN':>6} | {'sb−mk':>7} {'sb−dms':>7} {'sb−GDN':>7} | {'dsk 的增量':>9}")
    for g in GAPS:
        print(f'{g:>5} | {gs[g]:>6.2f} {gm[g]:>6.2f} {gd[g]:>6.2f} {gg[g]:>6.2f} | {gs[g] - gm[g]:>+7.2f} {gs[g] - gd[g]:>+7.2f} {gs[g] - gg[g]:>+7.2f}')

print()
print('=== 预注册判读（机械执行）===')
LM_LINE = ppl[MK][3] * 1.015
print(f'晋级 160k：召回 gain 相对 dmk@80k 提升 ≥ 0.10 的 gap ≥ 2/5，且没有任何 gap 落后 dmk@80k 超过 0.05，且 @384 ≤ {LM_LINE:.2f}（dmk@80k {ppl[MK][3]:.2f} 的 +1.5%）')
if not present:
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
else:
    n_up = sum(1 for g in GAPS if gs[g] - gm[g] >= 0.10)
    n_down = sum(1 for g in GAPS if gs[g] < gm[g] - 0.05)
    lm_ok = ppl[SB][3] <= LM_LINE
    n_gdn = sum(1 for g in GAPS if gs[g] >= gg[g])
    n_len = sum(1 for i in range(len(LENGTHS)) if ppl[SB][i] <= ppl[MK][i])
    verdict = '晋级 160k' if (n_up >= 2 and n_down == 0 and lm_ok) else '未通过'
    print(f'{NAME[SB]}：提升 ≥0.10 的 gap {n_up}/5（需 ≥2）| 落后 >0.05 的 gap {n_down}/5（需 0）| @384 {ppl[SB][3]:.2f}（{"≤" if lm_ok else ">"} {LM_LINE:.2f}）'
          f'| 对 GDN 的 gain 不劣 {n_gdn}/5 | LM 对 dmk@80k 不劣的长度 {n_len}/7 → {verdict}')
print()
print('VERDICT: ' + verdict)
