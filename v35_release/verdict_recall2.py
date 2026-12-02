# -*- coding: utf-8 -*-
"""verdict_recall2.py — RECALL-2 筛选（移位写入 dsk@80k / dmk@80k）的预注册判读执行器
判据先于结果成文（REPORT_v35.md「📐 预注册：RECALL-2 筛选」，2026-12-02 发射前），本脚本只做机械执行。
对照：dms@80k（同协议内部对照）与 GDN@160k（等 token 对手）。被 40k 守门终止的变体按"未通过"记，不要求其 bench 行。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
SK, MK, D, G = 'full_v53dsk_80k', 'full_v53dmk_80k', 'full_v53dms_80k', 'full_gdn_160k'
NAME = {SK: 'dsk@80k', MK: 'dmk@80k', D: 'dms@80k', G: 'GDN@160k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = os.environ.get('RECALL2_RESULTS', 'v35_release/results/longrange_results_recall2_screen.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
killed = {k: os.path.exists(f'/mnt/e/OpenASH_loom/{k}/KILLED_40k') for k in (SK, MK)}
present = [k for k in (SK, MK) if k in R['A_len_ppl']]
missing = [k for k in (D, G) if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks the reference keys %s - refuse to pass a verdict' % (RES, missing))
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in present + [D, G]}
RB = R['B_recall']
GAPS = sorted(int(g) for g in RB)
print(f'结果文件: {RES}')
for k in (SK, MK):
    if k not in present:
        print(f'{NAME[k]}：无 bench 结果（{"被 40k 守门终止" if killed[k] else "未跑完"}）→ 按未通过处理')


def gains(k):
    return {g: RB[str(g)][k][2] for g in GAPS}


if present:
    print()
    print('=== LM（ppl；变体列括号内为对 dms@80k 的相对变化，正 = 更差）===')
    print(f"{'L':>6} " + ' '.join(f'{NAME[k]:>15}' for k in present) + f" {'dms@80k':>9} {'GDN@160k':>9}")
    for i, L in enumerate(LENGTHS):
        row = f'{L:>6} '
        for k in present:
            row += f'{ppl[k][i]:>7.2f}({(ppl[k][i] / ppl[D][i] - 1) * 100:+5.1f}%) '
        row += f'{ppl[D][i]:>9.2f} {ppl[G][i]:>9.2f}'
        print(row)
    print()
    print('=== 召回 gain（fresh − repeat CE，越高越好）===')
    gd, gg = gains(D), gains(G)
    print(f"{'gap':>5} | " + ' '.join(f'{NAME[k][:3]:>6}' for k in present) + f" {'dms':>6} {'GDN':>6} | "
          + ' '.join(f'{NAME[k][:3] + "−dms":>8}' for k in present) + ' | ' + ' '.join(f'{NAME[k][:3] + "−GDN":>8}' for k in present))
    for g in GAPS:
        row = f'{g:>5} | ' + ' '.join(f'{RB[str(g)][k][2]:>6.2f}' for k in present) + f' {gd[g]:>6.2f} {gg[g]:>6.2f} | '
        row += ' '.join(f'{RB[str(g)][k][2] - gd[g]:>+8.2f}' for k in present) + ' | '
        row += ' '.join(f'{RB[str(g)][k][2] - gg[g]:>+8.2f}' for k in present)
        print(row)

print()
print('=== 预注册判读（机械执行）===')
LM_LINE = ppl[D][3] * 1.015
print(f'晋级线：召回 gain 相对 dms@80k 提升 ≥ 0.10 的 gap ≥ 3/5，且 @384 ≤ {LM_LINE:.2f}（dms@80k {ppl[D][3]:.2f} 的 +1.5%）')
verdicts = {}
gd, gg = gains(D), gains(G)
for k in (SK, MK):
    if k not in present:
        verdicts[k] = '未通过（被 40k 守门终止）' if killed[k] else '未通过（无结果）'
        print(f'{NAME[k]}：{verdicts[k]}')
        continue
    n_imp = sum(1 for g in GAPS if RB[str(g)][k][2] - gd[g] >= 0.10)
    lm_ok = ppl[k][3] <= LM_LINE
    n_gdn = sum(1 for g in GAPS if RB[str(g)][k][2] >= gg[g])
    n_len = sum(1 for i in range(len(LENGTHS)) if ppl[k][i] <= ppl[D][i])
    verdicts[k] = '晋级 160k' if (n_imp >= 3 and lm_ok) else '未通过'
    print(f'{NAME[k]}：gain 提升 ≥0.10 的 gap {n_imp}/5（需 ≥3）| @384 {ppl[k][3]:.2f}（{"≤" if lm_ok else ">"} {LM_LINE:.2f}）'
          f'| 对 GDN 的 gain 不劣 {n_gdn}/5 | LM 对 dms@80k 不劣的长度 {n_len}/7，@1024 {(ppl[k][5] / ppl[D][5] - 1) * 100:+.1f}%、'
          f'@2048 {(ppl[k][6] / ppl[D][6] - 1) * 100:+.1f}% → {verdicts[k]}')

print()
print('=== 训练期验证 ppl（每 16000 步；对齐 dms@80k）===')
try:
    def curve(path, key):
        lg = json.load(open(path, encoding='utf-8'))['log']
        return {r['step']: math.exp(r[key]) for r in lg if key in r}
    paths = {SK: '/mnt/e/OpenASH_loom/full_v53dsk_80k/train_log.json',
             MK: '/mnt/e/OpenASH_loom/full_v53dmk_80k/train_log.json',
             D: '/mnt/f/OpenASH2605/full_v53dms_80k/train_log.json'}
    c = {}
    for k, p in paths.items():
        try:
            c[k] = curve(p, 'val_loss')
        except Exception:
            c[k] = {}
    steps = sorted(c[D])
    cols = [k for k in (SK, MK, D) if c[k]]
    print(f"{'step':>7} " + ' '.join(f'{NAME[k]:>9}' for k in cols))
    for s in steps:
        if s % 16000 == 0 or s == steps[-1]:
            print(f'{s:>7d} ' + ' '.join(f'{c[k].get(s, float("nan")):>9.2f}' for k in cols))
except Exception as e:
    print(f'（训练日志读取失败：{repr(e)[:160]}）')

print()
print('VERDICT: ' + ' | '.join(f'{NAME[k]} {v}' for k, v in verdicts.items()))
