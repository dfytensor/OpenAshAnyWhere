# -*- coding: utf-8 -*-
"""compare_lc.py — 2×2 汇总（诊断，不做判读）：{dmk, GDN} × {窗长 384 续训, 窗长 2048 续训}，各 100,012,032 token，配方相同。
   读 v35_release/results/longrange_results_lc_ctrl.json（六个模型同场）。对每个长度打印：
     父模型 → 窗长 384 续训（配方本身带来的变化）→ 窗长 2048 续训（长序列训练额外带来的变化）
   以及召回 gain。目的：把 LC-1 里 GDN 的大幅提升拆成「续训配方」与「长序列训练」两部分。"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
K = {'D0': 'full_v53dmk_160k', 'D3': 'full_v53dmk_160k_tc384', 'D2': 'full_v53dmk_160k_lc100m',
     'G0': 'full_gdn_320k', 'G3': 'full_gdn_320k_tc384', 'G2': 'full_gdn_320k_lc100m'}
NAME = {'D0': 'dmk@160k', 'D3': 'dmk 续训@384', 'D2': 'dmk 续训@2048', 'G0': 'GDN@320k', 'G3': 'GDN 续训@384', 'G2': 'GDN 续训@2048'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = 'v35_release/results/longrange_results_lc_ctrl.json'
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
missing = [k for k in K.values() if k not in R['A_len_ppl']]
assert not missing, 'results lack keys: %s' % missing
ppl = {t: [x[2] for x in R['A_len_ppl'][k]] for t, k in K.items()}
GAPS = sorted(int(g) for g in R['B_recall'])
gain = {t: [R['B_recall'][str(g)][k][2] for g in GAPS] for t, k in K.items()}


def row(title, a):
    print('%-18s %s' % (title, ' '.join('%7.2f' % v for v in a)))


def rel(title, a, b):
    print('%-18s %s' % (title, ' '.join('%+6.1f%%' % ((x / y - 1) * 100) for x, y in zip(a, b))))


print('LM 困惑度（越低越好）；长度: ' + ' '.join('%7d' % L for L in LENGTHS))
row('', LENGTHS)
for t in ('D0', 'D3', 'D2'):
    row(NAME[t], ppl[t])
rel('  续训@384 对父', ppl['D3'], ppl['D0'])
rel('  续训@2048 对父', ppl['D2'], ppl['D0'])
rel('  2048 对 384 续训', ppl['D2'], ppl['D3'])
for t in ('G0', 'G3', 'G2'):
    row(NAME[t], ppl[t])
rel('  续训@384 对父', ppl['G3'], ppl['G0'])
rel('  续训@2048 对父', ppl['G2'], ppl['G0'])
rel('  2048 对 384 续训', ppl['G2'], ppl['G3'])
print()
rel('dmk 对 GDN（父模型）', ppl['D0'], ppl['G0'])
rel('dmk 对 GDN（都续训@384）', ppl['D3'], ppl['G3'])
rel('dmk 对 GDN（都续训@2048）', ppl['D2'], ppl['G2'])
print()
print('召回 gain（fresh − repeat CE）；gap: ' + ' '.join('%7d' % g for g in GAPS))
for t in ('D0', 'D3', 'D2', 'G0', 'G3', 'G2'):
    print('%-18s %s' % (NAME[t], ' '.join('%7.2f' % v for v in gain[t])))
print('COMPARE LC DONE')
