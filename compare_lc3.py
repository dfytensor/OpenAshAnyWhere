# -*- coding: utf-8 -*-
"""compare_lc3.py — LC-C3 汇总（诊断，不做判读）：同样的 1 亿 token 续训配方（窗长 384），按每步 token 数排开。
     dmk：12288（LC-C）/ 24576（LC-C3）        GDN：6144（LC-C2）/ 12288（LC-C）/ 24576（LC-C3）
   并给出同每步 token 数下的 dmk 对 GDN。读 v35_release/results/longrange_results_lc_ctrl3.json。"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
K = [('D0', 'full_v53dmk_160k', 'dmk@160k 原版'),
     ('D12', 'full_v53dmk_160k_tc384', 'dmk 续训 12288/步'),
     ('D24', 'full_v53dmk_160k_tc384bs64', 'dmk 续训 24576/步'),
     ('G0', 'full_gdn_320k', 'GDN@320k 原版'),
     ('G6', 'full_gdn_320k_tc384bs16', 'GDN 续训 6144/步'),
     ('G12', 'full_gdn_320k_tc384', 'GDN 续训 12288/步'),
     ('G24', 'full_gdn_320k_tc384bs64', 'GDN 续训 24576/步')]
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = 'v35_release/results/longrange_results_lc_ctrl3.json'
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
missing = [k for _, k, _ in K if k not in R['A_len_ppl']]
assert not missing, 'results lack keys: %s' % missing
ppl = {t: [x[2] for x in R['A_len_ppl'][k]] for t, k, _ in K}
GAPS = sorted(int(g) for g in R['B_recall'])
gain = {t: [R['B_recall'][str(g)][k][2] for g in GAPS] for t, k, _ in K}


def row(title, a, fmt='%7.2f'):
    print('%-22s %s' % (title, ' '.join(fmt % v for v in a)))


def rel(title, a, b):
    row(title, [(x / y - 1) * 100 for x, y in zip(a, b)], '%+6.1f%%')


print('LM 困惑度（越低越好）；长度: ' + ' '.join('%7d' % L for L in LENGTHS))
for t, _, name in K[:3]:
    row(name, ppl[t])
rel('  12288/步 对原版', ppl['D12'], ppl['D0'])
rel('  24576/步 对原版', ppl['D24'], ppl['D0'])
rel('  24576 对 12288', ppl['D24'], ppl['D12'])
for t, _, name in K[3:]:
    row(name, ppl[t])
rel('  6144/步 对原版', ppl['G6'], ppl['G0'])
rel('  12288/步 对原版', ppl['G12'], ppl['G0'])
rel('  24576/步 对原版', ppl['G24'], ppl['G0'])
rel('  24576 对 12288', ppl['G24'], ppl['G12'])
print()
rel('dmk 对 GDN（原版）', ppl['D0'], ppl['G0'])
rel('dmk 对 GDN（都 12288/步）', ppl['D12'], ppl['G12'])
rel('dmk 对 GDN（都 24576/步）', ppl['D24'], ppl['G24'])
print()
print('召回 gain（fresh − repeat CE）；gap: ' + ' '.join('%7d' % g for g in GAPS))
for t, _, name in K:
    print('%-22s %s' % (name, ' '.join('%7.2f' % v for v in gain[t])))
print('COMPARE LC3 DONE')
