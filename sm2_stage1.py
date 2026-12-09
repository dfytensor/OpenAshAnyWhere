# -*- coding: utf-8 -*-
"""sm_stage1.py — chain_sm2.sh 在 A 臂（dw）跑完后调用：打印 dw 对 dy@80k 在最后四个验证点（56k–80k）上 ppl 比值的几何均值（百分数）。
   链用它决定要不要跑对照臂（≤ −2.00 则按预注册跳过）。只读 train_log.json，CPU。"""
import json
import math

E = '/mnt/e/OpenASH_loom/'


def curve(key):
    j = json.load(open(E + key + '/train_log.json', encoding='utf-8'))
    return {int(r['step']): float(r['val_loss']) for r in j['log'] if 'val_loss' in r}


a, b = curve('full_v53dw_80k'), curve('full_v53dy_80k')
last = [56000, 64000, 72000, 80000]
print('%.3f' % ((math.exp(sum(a[s] - b[s] for s in last) / len(last)) - 1) * 100))
