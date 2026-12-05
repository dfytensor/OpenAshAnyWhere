# -*- coding: utf-8 -*-
"""verdict_recall5.py — RECALL-5 筛选（状态位置码本 dmp@80k）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：RECALL-5 筛选」，2026-12-05 发射前），本脚本只做机械执行。
对照：dmk@80k（主对照，当前旗舰的 80k 版）、dms@80k、GDN@160k（等 token 对手）。被 40k 守门终止按"未通过"记。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
P, MK, D, G = 'full_v53dmp_80k', 'full_v53dmk_80k', 'full_v53dms_80k', 'full_gdn_160k'
NAME = {P: 'dmp@80k', MK: 'dmk@80k', D: 'dms@80k', G: 'GDN@160k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = os.environ.get('RECALL5_RESULTS', 'v35_release/results/longrange_results_recall5_dmp.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
killed = os.path.exists(f'/mnt/e/OpenASH_loom/{P}/KILLED_40k')
missing = [k for k in (MK, D, G) if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks reference keys %s - refuse to pass a verdict' % (RES, missing))
present = P in R['A_len_ppl']
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in list((MK, D, G)) + ([P] if present else [])}
RB = R['B_recall']
GAPS = sorted(int(g) for g in RB)
print(f'结果文件: {RES}')
if not present:
    print(f'{NAME[P]}：无 bench 结果（{"被 40k 守门终止" if killed else "未跑完"}）→ 按未通过处理')


def gains(k):
    return {g: RB[str(g)][k][2] for g in GAPS}


gm, gd, gg = gains(MK), gains(D), gains(G)
if present:
    gp = gains(P)
    print()
    print('=== LM（ppl；dmp 列括号内为对 dmk@80k 的相对变化，正 = 更差）===')
    print(f"{'L':>6} {'dmp@80k':>15} {'dmk@80k':>9} {'dms@80k':>9} {'GDN@160k':>9} | {'dmp−GDN':>8}")
    for i, L in enumerate(LENGTHS):
        print(f'{L:>6} {ppl[P][i]:>7.2f}({(ppl[P][i] / ppl[MK][i] - 1) * 100:+5.1f}%) {ppl[MK][i]:>9.2f} {ppl[D][i]:>9.2f} {ppl[G][i]:>9.2f} | '
              f'{(ppl[P][i] / ppl[G][i] - 1) * 100:>+7.2f}%')
    print()
    print('=== 召回 gain（fresh − repeat CE，越高越好）===')
    print(f"{'gap':>5} | {'dmp':>6} {'dmk':>6} {'dms':>6} {'GDN':>6} | {'mp−mk':>7} {'mp−dms':>7} {'mp−GDN':>7}")
    for g in GAPS:
        print(f'{g:>5} | {gp[g]:>6.2f} {gm[g]:>6.2f} {gd[g]:>6.2f} {gg[g]:>6.2f} | {gp[g] - gm[g]:>+7.2f} {gp[g] - gd[g]:>+7.2f} {gp[g] - gg[g]:>+7.2f}')
    print()
    print('=== 利用曲线（L=384，8 桶，loss）===')
    for k in (P, MK, G):
        print(f"   {NAME[k]:>9}: " + ' '.join(f'{x:5.2f}' for x in R['C_pos'][k]))
    nb = sum(1 for i in range(8) if R['C_pos'][P][i] <= R['C_pos'][MK][i])
    print(f'   dmp 利用曲线不劣于 dmk@80k 的桶数 {nb}/8')

print()
print('=== 预注册判读（机械执行）===')
LM384 = ppl[MK][3] * 1.015
LM2048 = ppl[MK][6] * 0.995
print(f'晋级 160k 需同时满足：')
print(f'  (1) @384 ≤ {LM384:.2f}（dmk@80k {ppl[MK][3]:.2f} 的 +1.5%）')
print(f'  (2) 没有任何 gap 的召回 gain 落后 dmk@80k 超过 0.05')
print(f'  (3) @2048 ≤ {LM2048:.3f}（dmk@80k {ppl[MK][6]:.2f} 的 −0.5%）且 @1024 ≤ {ppl[MK][5]:.2f}（不差于 dmk@80k）')
if not present:
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
    print(f'{NAME[P]}：{verdict}')
else:
    c1 = ppl[P][3] <= LM384
    n_down = sum(1 for g in GAPS if gp[g] < gm[g] - 0.05)
    c2 = n_down == 0
    c3a = ppl[P][6] <= LM2048
    c3b = ppl[P][5] <= ppl[MK][5]
    c3 = c3a and c3b
    verdict = '晋级 160k' if (c1 and c2 and c3) else '未通过'
    print(f'  (1) @384 {ppl[P][3]:.2f} {"≤" if c1 else ">"} {LM384:.2f} → {"过" if c1 else "未过"}')
    print(f'  (2) 落后 dmk@80k 超过 0.05 的 gap {n_down}/5 → {"过" if c2 else "未过"}')
    print(f'  (3) @2048 {ppl[P][6]:.2f} {"≤" if c3a else ">"} {LM2048:.3f}；@1024 {ppl[P][5]:.2f} {"≤" if c3b else ">"} {ppl[MK][5]:.2f} → {"过" if c3 else "未过"}')
    print(f'{NAME[P]} → {verdict}')
    print()
    print('注（预注册已写明）：(3) 的 0.5% 门槛贴近单次训练的噪声（未测多种子），即使过线也只是提示性证据，需 160k 与第二种子确认。')

print()
print('=== 训练期验证 ppl（每 16000 步；对齐 dmk@80k）===')
try:
    def curve(path, key):
        lg = json.load(open(path, encoding='utf-8'))['log']
        return {r['step']: math.exp(r[key]) for r in lg if key in r}
    c = {}
    for k, p in ((P, '/mnt/e/OpenASH_loom/full_v53dmp_80k/train_log.json'), (MK, '/mnt/e/OpenASH_loom/full_v53dmk_80k/train_log.json'),
                 (D, '/mnt/f/OpenASH2605/full_v53dms_80k/train_log.json')):
        try:
            c[k] = curve(p, 'val_loss')
        except Exception:
            c[k] = {}
    steps = sorted(c.get(D, {}))
    cols = [k for k in (P, MK, D) if c.get(k)]
    print(f"{'step':>7} " + ' '.join(f'{NAME[k]:>9}' for k in cols))
    for s in steps:
        if s % 16000 == 0:
            print(f'{s:>7d} ' + ' '.join(f'{c[k].get(s, float("nan")):>9.2f}' for k in cols))
except Exception as e:
    print(f'（训练日志读取失败：{repr(e)[:160]}）')
print()
print('VERDICT: ' + verdict)
