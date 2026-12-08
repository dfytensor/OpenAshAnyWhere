# -*- coding: utf-8 -*-
"""diag_fair1.py — FAIR-1 的事后核对（只读，CPU，约 5 秒）。B 臂在 40k 守门被终止，链跳过了 bench；
   这里用补跑的官方 bench（longrange_results_fair1.json、pos2048_fair1.json）和各 run 的训练期验证曲线，
   把「公平配方下的 GDN」放在所有既有参照旁边。不是预注册判据。"""
import json
import math
import os
import statistics
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
E, F = '/mnt/e/OpenASH_loom/', '/mnt/f/OpenASH2605/'
R = json.load(open('v35_release/results/longrange_results_fair1.json', encoding='utf-8'))
P = json.load(open('v35_release/results/pos2048_fair1.json', encoding='utf-8'))
GF, DMK, G32, DY8 = 'full_gdn_bs32_160k', 'full_v53dmk_160k', 'full_gdn_320k', 'full_v53dy_80k'
G16 = 'full_gdn_160k'
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]


def curve(path, key):
    j = json.load(open(path, encoding='utf-8'))
    out = {}
    for e in j['log']:
        if key in e:
            out[int(e['step'])] = float(e[key])
    return out, j


cf, jf = curve(E + GF + '/train_log.json', 'val_loss')
cfL = {L: curve(E + GF + '/train_log.json', 'val_loss_L%d' % L)[0] for L in (1024, 2048)}
cm, jm = curve(E + DMK + '/train_log.json', 'val_loss')
c3, j3 = curve(E + G32 + '/train_log.json', 'val')
c1, j1 = curve(F + G16 + '/train_log.json', 'val')
cy, jy = curve(E + DY8 + '/train_log.json', 'val_loss')
for k, (n, c, m) in (('GDN 公平配方 bs32×160k', (GF, cf, jf['log'][-1]['ms_per_step'])), ('dmk@160k bs32×160k', (DMK, cm, jm['log'][-1]['ms_per_step'])),
                     ('GDN@320k bs16×320k', (G32, c3, j3['log'][-1]['ms_per_step'])), ('GDN@160k bs16×160k', (G16, c1, j1['log'][-1]['ms_per_step'])),
                     ('dy@80k bs32×80k', (DY8, cy, jy['log'][-1]['ms_per_step']))):
    last = max(c)
    print('%-26s 参数 %s | 最后一步 %6d = %.2fB token | 末点验证 ppl %.3f | 累计 %.0f ms/步' % (
        k, f"{jm['params'] if k.startswith('dmk') else (jy['params'] if k.startswith('dy') else jf['params']):,}", last, last * (6144 if 'bs16' in k else 12288) / 1e9,
        math.exp(c[last]), m))

print()
print('=== 1. 官方 bench（末点，ppl）：公平配方 GDN 对各参照 ===')
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (GF, DMK, G32, DY8) if k in R['A_len_ppl']}
print('%6s | %10s | %10s %7s | %10s %7s | %10s %7s' % ('L', 'GDN 公平', 'dmk@160k', '对GDN', 'GDN@320k', '对GDN', 'dy@80k', '对GDN'))
for i, L in enumerate(LENGTHS):
    row = '%6d | %10.2f' % (L, ppl[GF][i])
    for k in (DMK, G32, DY8):
        row += ' | %10.2f %+6.1f%%' % (ppl[k][i], (ppl[k][i] / ppl[GF][i] - 1) * 100)
    print(row)
print('   读法：dy@80k 只训了一半的步数（2 epochs），它的列只作量级参照。')
print()
print('=== 2. L=2048 逐位置 ppl（留出切片，不重叠窗口）===')
for k, lab in ((GF, 'GDN 公平'), (DMK, 'dmk@160k'), (G32, 'GDN@320k'), (DY8, 'dy@80k')):
    if k in P:
        print('  %-10s 整体 %.3f | 位置 0–383 %.3f | 位置 1024–2047 %.3f' % (lab, P[k]['overall'], P[k]['near'], P[k]['far']))
print()
print('=== 3. 召回 gain（fresh − repeat CE，越高越好）===')
GAPS = sorted(int(g) for g in R['B_recall'])
print('%5s | %8s | %8s %7s | %8s %7s | %8s %7s' % ('gap', 'GDN 公平', 'dmk@160k', '−GDN', 'GDN@320k', '−GDN', 'dy@80k', '−GDN'))
for g in GAPS:
    v = {k: R['B_recall'][str(g)][k][2] for k in (GF, DMK, G32, DY8)}
    print('%5d | %8.2f | %8.2f %+7.2f | %8.2f %+7.2f | %8.2f %+7.2f' % (g, v[GF], v[DMK], v[DMK] - v[GF], v[G32], v[G32] - v[GF], v[DY8], v[DY8] - v[GF]))
m = {k: sum(R['B_recall'][str(g)][k][2] - R['B_recall'][str(g)][GF][2] for g in GAPS) / len(GAPS) for k in (DMK, G32, DY8)}
print('   五个 gap 的均值差：dmk@160k %+.3f | GDN@320k %+.3f | dy@80k %+.3f' % (m[DMK], m[G32], m[DY8]))
print()
print('=== 4. 训练期验证 ppl（L=384）：公平配方 GDN 对各参照 ===')
print('   4a. 对 dmk@160k（同配方：bs32、种子 23、160k 步、同数据顺序）')
common = sorted(set(cf) & set(cm))
r = [(s, math.exp(cm[s]), math.exp(cf[s]), (math.exp(cm[s]) / math.exp(cf[s]) - 1) * 100) for s in common]
for s, a, b, d in r:
    print('      %7d 步：dmk %.3f | GDN %.3f | dmk 高 %+.1f%%' % (s, a, b, d))
last7 = r[-7:]
print('      最后 7 个点：dmk 高 %+.1f%% ~ %+.1f%%，均值 %+.1f%%' % (min(x[3] for x in last7), max(x[3] for x in last7), statistics.mean(x[3] for x in last7)))
print('   4b. 对 GDN 的旧配方（bs16；按 token 数对齐：bs16 的 2 步 = bs32 的 1 步）')
for s in (40000, 80000, 120000, 160000):
    a = math.exp(c1[2 * s]) if 2 * s in c1 else float('nan')
    b = math.exp(c3[2 * s]) if 2 * s in c3 else float('nan')
    print('      bs32 第 %6d 步（%.2fB token）：公平配方 GDN %.3f | GDN@160k 脚本（160k 调度）%.3f（高 %+.1f%%）| GDN@320k 脚本（320k 调度）%.3f（高 %+.1f%%）' % (
        s, s * 12288 / 1e9, math.exp(cf[s]), a, (a / math.exp(cf[s]) - 1) * 100, b, (b / math.exp(cf[s]) - 1) * 100))
print('   4c. 对 dy@80k（80k 调度；只比共同的验证点）')
for s in sorted(set(cf) & set(cy)):
    if s % 16000 == 0:
        a, b = math.exp(cy[s]), math.exp(cf[s])
        print('      第 %6d 步：dy %.3f | GDN 公平 %.3f | dy 高 %+.1f%%' % (s, a, b, (a / b - 1) * 100))
print('   4d. 公平配方 GDN 在三个长度上的验证 ppl（每 8000 步）')
for s in sorted(cf):
    if s % 16000 == 0:
        print('      %7d：@384 %.3f | @1024 %.3f | @2048 %.3f' % (s, math.exp(cf[s]), math.exp(cfL[1024][s]), math.exp(cfL[2048][s])))
print('DIAG FAIR1 DONE')
