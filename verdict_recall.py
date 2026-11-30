# -*- coding: utf-8 -*-
"""verdict_recall.py — RECALL-终局（侧记忆做大 dms8@160k）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：RECALL-终局」，2026-11-30 发射前），本脚本只做机械执行，晋级规则预先写死。
对局：dms8@160k 对 GDN@320k（召回轴，主判据）与 dms@160k（LM 代价）。3 epoch 中途点只记录。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

A, B, C = 'full_v53dms8_160k', 'full_gdn_320k', 'full_v53dms_160k'
A3, B3, C3 = 'full_v53dms8_120k', 'full_gdn_240k', 'full_v53dms_120k'
NAME = {A: 'dms8@160k', B: 'GDN@320k', C: 'dms@160k', A3: 'dms8@120k', B3: 'GDN@240k', C3: 'dms@120k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = os.environ.get('RECALL_RESULTS', 'v35_release/results/longrange_results_recall_dms8.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
need = (A, B, C, A3, B3, C3)
missing = [k for k in need if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks keys %s (has %s) - refuse to pass a verdict on a partial bench'
                     % (RES, missing, list(R['A_len_ppl'])))
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in need}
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


n4 = lm_table(A, B, C, '=== LM，4 epoch（同 1.966B tokens）；负 = dms8 更好 ===')
n3 = lm_table(A3, B3, C3, '=== LM，3 epoch 中途对照（各自调度的 75% 处；只记录）===')

print()
print('=== 召回（主判据轴）===')
print(f"{'gap':>5} | {'dms8 gain':>9} {'GDN gain':>8} {'dms gain':>8} | {'8−GDN':>7} {'8−dms':>7} || {'dms8 rep':>8} {'GDN rep':>7} {'dms rep':>7}")
g8, gg, gd = {}, {}, {}
for g in GAPS:
    g8[g], gg[g], gd[g] = RB[str(g)][A][2], RB[str(g)][B][2], RB[str(g)][C][2]
    r8, rg, rd = RB[str(g)][A][0], RB[str(g)][B][0], RB[str(g)][C][0]
    print(f'{g:>5} | {g8[g]:>9.2f} {gg[g]:>8.2f} {gd[g]:>8.2f} | {g8[g] - gg[g]:>+7.2f} {g8[g] - gd[g]:>+7.2f} || {r8:>8.2f} {rg:>7.2f} {rd:>7.2f}')
n_gain = sum(1 for g in GAPS if g8[g] >= gg[g])
n_rep = sum(1 for g in GAPS if RB[str(g)][A][0] <= RB[str(g)][B][0])
n_improve = sum(1 for g in GAPS if g8[g] - gd[g] >= 0.05)

print()
print('=== 预注册判读（机械执行）===')
if n_gain >= 4:
    v1 = '召回追平/超越 GDN 成立'
elif n_gain >= 2:
    v1 = '部分改善'
else:
    v1 = '未改善'
print(f'1. 主判据：gain dms8 ≥ GDN 的 gap 数 {n_gain}/5（rep CE dms8 ≤ GDN：{n_rep}/5）→ {v1}')
print(f'2. 相对 dms@160k 的召回变化：gain 提升 ≥ 0.05 的 gap 数 {n_improve}/5（假说要求 ≥ 3，否则是"容量不是瓶颈"的证据）')
lm_win = ppl[A][3] < ppl[B][3]
print(f'3. LM 守门（对 GDN@320k）：@384 dms8 {ppl[A][3]:.2f} 对 GDN {ppl[B][3]:.2f}（{(ppl[A][3] / ppl[B][3] - 1) * 100:+.2f}%）→ '
      f'{"保住等 token 头条" if lm_win else "未保住"}；长度不劣 {n4}/7；@1024 {(ppl[A][5] / ppl[B][5] - 1) * 100:+.2f}%，@2048 {(ppl[A][6] / ppl[B][6] - 1) * 100:+.2f}%')
cost = (ppl[A][3] / ppl[C][3] - 1) * 100
print(f'4. LM 代价（对 dms@160k）：@384 {cost:+.2f}% → {"代价可接受（≤ 2%）" if cost <= 2.0 else "FFN 压缩代价过高（> 2%）"}'
      f'；@2048 {(ppl[A][6] / ppl[C][6] - 1) * 100:+.2f}%')
if n_gain >= 4 and lm_win:
    promo = '晋级：dms8 取代 dms 成为旗舰（召回与 LM 双达标）'
elif n_gain >= 4:
    promo = '记为"召回优先配方"，不取代旗舰（LM@384 未保住对 GDN 的领先）'
else:
    promo = f'记录为权衡点，不取代旗舰（主判据 {n_gain}/5 未达 4/5）'
print(f'5. 晋级规则（预先写死）：{promo}')
print(f'6. 3 epoch 中途对照：@384 dms8@120k {ppl[A3][3]:.2f} 对 GDN@240k {ppl[B3][3]:.2f}、dms@120k {ppl[C3][3]:.2f}；长度不劣 {n3}/7')
print('7. 利用曲线（L=384，8 桶，loss）：')
for k in (A, B, C):
    print(f"   {NAME[k]:>10}: " + ' '.join(f'{x:5.2f}' for x in R['C_pos'][k]))

print()
print('=== 训练期验证 ppl（按 epoch 对齐：dms8/dms 每 40k 步 = 1 epoch，GDN 每 80k 步 = 1 epoch）===')
try:
    def curve(path, key):
        lg = json.load(open(path, encoding='utf-8'))['log']
        return {r['step']: math.exp(r[key]) for r in lg if key in r}
    a = curve('/mnt/e/OpenASH_loom/full_v53dms8_160k/train_log.json', 'val_loss')
    c = curve('/mnt/e/OpenASH_loom/full_v53dms_160k/train_log.json', 'val_loss')
    b = curve('/mnt/e/OpenASH_loom/full_gdn_320k/train_log.json', 'val')
    print(f"{'epoch':>6} {'dms8':>8} {'dms':>8} {'GDN':>8}")
    for e in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        sa, sc, sb = int(40000 * e), int(40000 * e), int(80000 * e)
        if sa in a and sc in c and sb in b:
            print(f'{e:>6.1f} {a[sa]:>8.2f} {c[sc]:>8.2f} {b[sb]:>8.2f}')
except Exception as e:
    print(f'（训练日志读取失败：{repr(e)[:160]}）')

print()
print(f"VERDICT: {v1}（gain {n_gain}/5）| 相对 dms 改善 ≥0.05 的 gap {n_improve}/5 | LM@384 对 GDN {'胜' if lm_win else '负'} | 对 dms {cost:+.2f}% | {promo.split('：')[0]}")
