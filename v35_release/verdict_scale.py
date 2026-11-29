# -*- coding: utf-8 -*-
"""verdict_scale.py — SCALE-终局（4 epoch 等 token 对局）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：SCALE-终局」，2026-11-29 发射前），本脚本只做机械执行。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

A, B, C, D = 'full_v53dms_160k', 'full_gdn_320k', 'full_v53dms_120k', 'full_gdn_240k'
NAME = {A: 'dms@160k(4ep)', B: 'GDN@320k(4ep)', C: 'dms@120k(3ep)', D: 'GDN@240k(3ep)'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = os.environ.get('SCALE_RESULTS', 'v35_release/results/longrange_results_scale4ep.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
missing = [k for k in (A, B, C, D) if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks keys %s (has %s) - refuse to pass a verdict on a partial bench'
                     % (RES, missing, list(R['A_len_ppl'])))
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (A, B, C, D)}
RB = R['B_recall']
GAPS = sorted(int(g) for g in RB)
print(f'结果文件: {RES}')


def table(x, y, title):
    print()
    print(title)
    print(f"{'L':>6} {NAME[x]:>16} {NAME[y]:>16} | {'差值':>8}")
    n_not_worse = 0
    for i, L in enumerate(LENGTHS):
        d = (ppl[x][i] / ppl[y][i] - 1) * 100
        n_not_worse += ppl[x][i] <= ppl[y][i]
        print(f'{L:>6} {ppl[x][i]:>16.2f} {ppl[y][i]:>16.2f} | {d:>+7.2f}%  {"胜" if d < 0 else ("平" if d == 0 else "负")}')
    return n_not_worse


n4 = table(A, B, '=== 主对局：4 epoch（同 1.966B tokens，105.20M vs 106.3M）；差值为负 = dms 更好 ===')
n3 = table(C, D, '=== 3 epoch 中途对照（各自调度的 75% 处；只记录，不作裁决）===')

print()
print('=== 预注册判读（机械执行）===')
win = ppl[A][3] < ppl[B][3]
print(f"1. 主判据（4 epoch @384）：dms@160k {ppl[A][3]:.2f} 对 GDN@320k {ppl[B][3]:.2f} → "
      f"{'成立：等规模等 token 超越 GDN' if win else '不成立：未越过'}（{(ppl[A][3] / ppl[B][3] - 1) * 100:+.2f}%）")
tag = '全长度超越' if n4 == 7 else ('多数不劣' if n4 >= 5 else '未达多数不劣')
print(f'2. 长度：dms ≤ GDN 的个数 {n4}/7 → {tag}；@1024 {(ppl[A][5] / ppl[B][5] - 1) * 100:+.2f}%，@2048 {(ppl[A][6] / ppl[B][6] - 1) * 100:+.2f}%')
print('3. 召回（如实标价）：')
print(f"{'gap':>6}  dms gain  GDN gain  差值  |  dms rep  GDN rep")
for g in GAPS:
    ga, gb = RB[str(g)][A][2], RB[str(g)][B][2]
    ra, rb = RB[str(g)][A][0], RB[str(g)][B][0]
    print(f'{g:>6}  {ga:8.2f}  {gb:8.2f}  {ga - gb:>+6.2f}  | {ra:8.2f}  {rb:8.2f}')
behind = [g for g in GAPS if RB[str(g)][A][2] < RB[str(g)][B][2]]
print(f"   → 4 epoch 处召回落后的 gap：{behind if behind else '无'}（记为剩余差距，不作主判据否决项）")
print('4. 利用曲线（L=384，8 桶，loss）：')
for k in (A, B, C, D):
    print(f"   {NAME[k]:>16}: " + ' '.join(f'{x:5.2f}' for x in R['C_pos'][k]))
print(f'5. 3 epoch 中途对照：@384 dms@120k {ppl[C][3]:.2f} 对 GDN@240k {ppl[D][3]:.2f}（{(ppl[C][3] / ppl[D][3] - 1) * 100:+.2f}%），'
      f'长度不劣 {n3}/7')

print()
print('=== 训练期验证 ppl（256 窗口，T=384；按 epoch 对齐：dms 每 40k 步 = 1 epoch，GDN 每 80k 步 = 1 epoch）===')
try:
    la = {r['step']: math.exp(r['val_loss']) for r in json.load(open('/mnt/e/OpenASH_loom/full_v53dms_160k/train_log.json', encoding='utf-8'))['log'] if 'val_loss' in r}
    lb = {r['step']: math.exp(r['val']) for r in json.load(open('/mnt/e/OpenASH_loom/full_gdn_320k/train_log.json', encoding='utf-8'))['log'] if 'val' in r}
    print(f"{'epoch':>6} {'dms':>8} {'GDN':>8} | {'差值':>8}")
    for e in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        sa, sb = int(40000 * e), int(80000 * e)
        if sa in la and sb in lb:
            print(f'{e:>6.1f} {la[sa]:>8.2f} {lb[sb]:>8.2f} | {(la[sa] / lb[sb] - 1) * 100:>+7.2f}%')
    print('   注：中途点处于各自余弦调度的中段（未退火），不能与已归档的 dms@80k 8.10 / GDN@160k 8.10（调度终点）直接比较。')
except Exception as e:
    print(f'（训练日志读取失败：{repr(e)[:160]}）')

print()
print(f"VERDICT: {'超越 GDN（4 epoch @384）' if win else '未越过（4 epoch @384）'} | 长度不劣 {n4}/7 | 召回落后 gap {len(behind)}/{len(GAPS)} | 3ep 不劣 {n3}/7")
