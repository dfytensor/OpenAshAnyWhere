# -*- coding: utf-8 -*-
"""compare_lc2.py — LC-C2 汇总（诊断，不做判读）：GDN@320k 的四个模型同场——
     原版 / 续训@384 每步 12288 token（LC-C）/ 续训@384 每步 6144 token 即原批大小（LC-C2）/ 续训@2048（LC-1）。
   读 v35_release/results/longrange_results_lc_ctrl2.json。"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
K = [('G0', 'full_gdn_320k', 'GDN@320k 原版'),
     ('G16', 'full_gdn_320k_tc384bs16', '续训@384 bs16'),
     ('G32', 'full_gdn_320k_tc384', '续训@384 bs32'),
     ('G2', 'full_gdn_320k_lc100m', '续训@2048')]
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
RES = 'v35_release/results/longrange_results_lc_ctrl2.json'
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


print('LM 困惑度（越低越好）；长度: ' + ' '.join('%7d' % L for L in LENGTHS))
for t, _, name in K:
    row(name, ppl[t])
print()
row('bs16 对原版', [(x / y - 1) * 100 for x, y in zip(ppl['G16'], ppl['G0'])], '%+6.1f%%')
row('bs32 对原版', [(x / y - 1) * 100 for x, y in zip(ppl['G32'], ppl['G0'])], '%+6.1f%%')
row('2048 对原版', [(x / y - 1) * 100 for x, y in zip(ppl['G2'], ppl['G0'])], '%+6.1f%%')
row('bs32 对 bs16', [(x / y - 1) * 100 for x, y in zip(ppl['G32'], ppl['G16'])], '%+6.1f%%')
print()
print('召回 gain（fresh − repeat CE）；gap: ' + ' '.join('%7d' % g for g in GAPS))
for t, _, name in K:
    print('%-22s %s' % (name, ' '.join('%7.2f' % v for v in gain[t])))
print('COMPARE LC2 DONE')
