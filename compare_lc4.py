# -*- coding: utf-8 -*-
"""compare_lc4.py — LC-C4 汇总（诊断，不做判读）：同样的 1 亿 token 续训配方（窗长 384），按每步 token 数排成阶梯。
     dmk：12288（LC-C）/ 24576（LC-C3）/ 49152（LC-C4）    GDN：6144（LC-C2）/ 12288 / 24576 / 49152
   49152、24576 两档与父模型取自本次 bench（同场）；12288 与 6144 两档取自此前各场的归档（表里注明）。
   并给出同每步 token 数下的 dmk 对 GDN。"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
BASE = 'v35_release/results/'
R = {}
for name in ('longrange_results_lc_ctrl3.json', 'longrange_results_lc_ctrl2.json', 'longrange_results_lc_ctrl4.json'):
    p = BASE + name if os.path.exists(BASE + name) else name.replace('longrange_results_', 'longrange_results')
    r = json.load(open(p, encoding='utf-8'))
    for sec in ('A_len_ppl', 'C_pos'):                       # 这两节按模型存：后读的场覆盖先读的（最新一场为准）
        R.setdefault(sec, {}).update(r[sec])
    for g, d in r['B_recall'].items():                       # 召回这一节是「距离 → 模型」两层：按距离逐段合并
        R.setdefault('B_recall', {}).setdefault(g, {}).update(d)
K = [('D0', 'full_v53dmk_160k', 'dmk@160k 原版'),
     ('D12', 'full_v53dmk_160k_tc384', 'dmk 续训 12288/步'),
     ('D24', 'full_v53dmk_160k_tc384bs64', 'dmk 续训 24576/步'),
     ('D48', 'full_v53dmk_160k_tc384bs128', 'dmk 续训 49152/步'),
     ('G0', 'full_gdn_320k', 'GDN@320k 原版'),
     ('G6', 'full_gdn_320k_tc384bs16', 'GDN 续训 6144/步'),
     ('G12', 'full_gdn_320k_tc384', 'GDN 续训 12288/步'),
     ('G24', 'full_gdn_320k_tc384bs64', 'GDN 续训 24576/步'),
     ('G48', 'full_gdn_320k_tc384bs128', 'GDN 续训 49152/步')]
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
for t, _, name in K[:4]:
    row(name, ppl[t])
rel('  12288 对原版', ppl['D12'], ppl['D0'])
rel('  24576 对原版', ppl['D24'], ppl['D0'])
rel('  49152 对原版', ppl['D48'], ppl['D0'])
rel('  24576 对 12288', ppl['D24'], ppl['D12'])
rel('  49152 对 24576', ppl['D48'], ppl['D24'])
for t, _, name in K[4:]:
    row(name, ppl[t])
rel('  6144 对原版', ppl['G6'], ppl['G0'])
rel('  12288 对原版', ppl['G12'], ppl['G0'])
rel('  24576 对原版', ppl['G24'], ppl['G0'])
rel('  49152 对原版', ppl['G48'], ppl['G0'])
rel('  12288 对 6144', ppl['G12'], ppl['G6'])
rel('  24576 对 12288', ppl['G24'], ppl['G12'])
rel('  49152 对 24576', ppl['G48'], ppl['G24'])
print()
rel('dmk 对 GDN（原版）', ppl['D0'], ppl['G0'])
rel('dmk 对 GDN（都 12288）', ppl['D12'], ppl['G12'])
rel('dmk 对 GDN（都 24576）', ppl['D24'], ppl['G24'])
rel('dmk 对 GDN（都 49152）', ppl['D48'], ppl['G48'])
print()
print('召回 gain（fresh − repeat CE）；gap: ' + ' '.join('%7d' % g for g in GAPS))
for t, _, name in K:
    print('%-22s %s' % (name, ' '.join('%7.2f' % v for v in gain[t])))
print('注：12288 / 6144 两档与各自原版的数字来自此前各场的 bench 归档，其余来自本次同场。')
print('COMPARE LC4 DONE')
