# -*- coding: utf-8 -*-
"""verdict_recall3.py — RECALL-3 终局（主记忆 MEM 头移位写入 dmk@160k）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：RECALL-2 筛选」第 3 条，2026-12-02 发射前），本脚本只做机械执行：
  召回 gain ≥ GDN@320k 的 gap ≥ 4/5，且 @384 < 7.83，且七长度不劣 ≥ 5/7。
对局：dmk@160k 对 GDN@320k（同 1.966B tokens，等规模 105.20M 对 106.3M）；dms@160k 为内部参照。3 epoch 中途点只记录。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

A, B, C = 'full_v53dmk_160k', 'full_gdn_320k', 'full_v53dms_160k'
A3, B3, C3 = 'full_v53dmk_120k', 'full_gdn_240k', 'full_v53dms_120k'
NAME = {A: 'dmk@160k', B: 'GDN@320k', C: 'dms@160k', A3: 'dmk@120k', B3: 'GDN@240k', C3: 'dms@120k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = os.environ.get('RECALL3_RESULTS', 'v35_release/results/longrange_results_recall3_dmk.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
need = (A, B, C)
missing = [k for k in need if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks keys %s (has %s) - refuse to pass a verdict on a partial bench'
                     % (RES, missing, list(R['A_len_ppl'])))
has3 = all(k in R['A_len_ppl'] for k in (A3, B3, C3))
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in need + ((A3, B3, C3) if has3 else ())}
RB = R['B_recall']
GAPS = sorted(int(g) for g in RB)
print(f'结果文件: {RES}')


def lm_table(x, y, z, title):
    print()
    print(title)
    print(f"{'L':>6} {NAME[x]:>10} {NAME[y]:>10} {NAME[z]:>10} | {'x vs y':>8} {'x vs z':>8}")
    n = 0
    for i, L in enumerate(LENGTHS):
        d1 = (ppl[x][i] / ppl[y][i] - 1) * 100
        d2 = (ppl[x][i] / ppl[z][i] - 1) * 100
        n += ppl[x][i] <= ppl[y][i]
        print(f'{L:>6} {ppl[x][i]:>10.2f} {ppl[y][i]:>10.2f} {ppl[z][i]:>10.2f} | {d1:>+7.2f}% {d2:>+7.2f}%')
    return n


n4 = lm_table(A, B, C, '=== LM，4 epoch（同 1.966B tokens）；负 = dmk 更好 ===')
n3 = lm_table(A3, B3, C3, '=== LM，3 epoch 中途对照（各自调度的 75% 处；只记录）===') if has3 else None

print()
print('=== 召回（主判据轴）===')
print(f"{'gap':>5} | {'dmk gain':>9} {'GDN gain':>8} {'dms gain':>8} | {'mk−GDN':>7} {'mk−dms':>7} || {'dmk rep':>8} {'GDN rep':>7} {'dms rep':>7}")
gm, gg, gd = {}, {}, {}
for g in GAPS:
    gm[g], gg[g], gd[g] = RB[str(g)][A][2], RB[str(g)][B][2], RB[str(g)][C][2]
    rm, rg, rd = RB[str(g)][A][0], RB[str(g)][B][0], RB[str(g)][C][0]
    print(f'{g:>5} | {gm[g]:>9.2f} {gg[g]:>8.2f} {gd[g]:>8.2f} | {gm[g] - gg[g]:>+7.2f} {gm[g] - gd[g]:>+7.2f} || {rm:>8.2f} {rg:>7.2f} {rd:>7.2f}')
n_gain = sum(1 for g in GAPS if gm[g] >= gg[g])
n_rep = sum(1 for g in GAPS if RB[str(g)][A][0] <= RB[str(g)][B][0])
n_improve = sum(1 for g in GAPS if gm[g] - gd[g] >= 0.05)
n_strict = sum(1 for g in GAPS if gm[g] > gg[g])

print()
print('=== 预注册判读（机械执行；判据 2026-12-02 发射前写死）===')
c1 = n_gain >= 4
lm384 = ppl[A][3]
c2 = lm384 < 7.83
c3 = n4 >= 5
print(f'1. 召回：gain dmk ≥ GDN@320k 的 gap 数 {n_gain}/5（严格大于 {n_strict}/5；rep CE dmk ≤ GDN：{n_rep}/5）'
      f'→ {"成立（≥ 4/5）" if c1 else "不成立（< 4/5）"}')
print(f'2. LM 头条：@384 dmk {lm384:.2f} 对写死的线 7.83（GDN@320k 同场实测 {ppl[B][3]:.2f}）→ {"成立" if c2 else "不成立"}')
print(f'3. LM 长度不劣：dmk ≤ GDN@320k 的长度 {n4}/7（需 ≥ 5）→ {"成立" if c3 else "不成立"}；'
      f'@1024 {(ppl[A][5] / ppl[B][5] - 1) * 100:+.2f}%，@2048 {(ppl[A][6] / ppl[B][6] - 1) * 100:+.2f}%')
print(f'4. 相对 dms@160k：召回 gain 提升 ≥ 0.05 的 gap 数 {n_improve}/5；@384 {(ppl[A][3] / ppl[C][3] - 1) * 100:+.2f}%，'
      f'@2048 {(ppl[A][6] / ppl[C][6] - 1) * 100:+.2f}%')
if c1 and c2 and c3:
    final = '终局通过：dmk@160k 在召回与 LM 两轴同时领先 GDN@320k → 取代 dms 成为旗舰'
elif c1:
    final = '召回追平/超越 GDN 成立，但 LM 守门未全过 → 记为"召回优先配方"，不取代旗舰'
else:
    final = f'记录为权衡点，不取代旗舰（召回主判据 {n_gain}/5 未达 4/5）'
print(f'5. 结论（预先写死）：{final}')
if has3:
    print(f'6. 3 epoch 中途对照：@384 dmk@120k {ppl[A3][3]:.2f} 对 GDN@240k {ppl[B3][3]:.2f}、dms@120k {ppl[C3][3]:.2f}；长度不劣 {n3}/7')
print('7. 利用曲线（L=384，8 桶，loss）：')
for k in (A, B, C):
    print(f"   {NAME[k]:>10}: " + ' '.join(f'{x:5.2f}' for x in R['C_pos'][k]))
nb = sum(1 for i in range(8) if R['C_pos'][A][i] <= R['C_pos'][B][i])
print(f'   dmk 利用曲线不劣于 GDN 的桶数 {nb}/8')

print()
print('=== 训练期验证 ppl（按 epoch 对齐：dmk/dms 每 40k 步 = 1 epoch，GDN 每 80k 步 = 1 epoch）===')
try:
    def curve(path, key):
        lg = json.load(open(path, encoding='utf-8'))['log']
        return {r['step']: math.exp(r[key]) for r in lg if key in r}
    a = curve('/mnt/e/OpenASH_loom/full_v53dmk_160k/train_log.json', 'val_loss')
    c = curve('/mnt/e/OpenASH_loom/full_v53dms_160k/train_log.json', 'val_loss')
    b = curve('/mnt/e/OpenASH_loom/full_gdn_320k/train_log.json', 'val')
    print(f"{'epoch':>6} {'dmk':>8} {'dms':>8} {'GDN':>8}")
    for e in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        sa, sc, sb = int(40000 * e), int(40000 * e), int(80000 * e)
        if sa in a and sc in c and sb in b:
            print(f'{e:>6.1f} {a[sa]:>8.2f} {c[sc]:>8.2f} {b[sb]:>8.2f}')
except Exception as e:
    print(f'（训练日志读取失败：{repr(e)[:160]}）')

print()
print(f"VERDICT: 召回 {n_gain}/5 | LM@384 {lm384:.2f} {'<' if c2 else '>='} 7.83 | 长度不劣 {n4}/7 | {final.split('：', 1)[0]}")
