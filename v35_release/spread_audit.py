# -*- coding: utf-8 -*-
"""spread_audit.py — 逐 checkpoint 核实"逐头衰减分化初始化"是否生效
永久头（h0-h2）的 kv_loga 不参与前向（只受权重衰减），其相互是否相等 = 初始化是散布还是统一"""
import glob
import os
import sys

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = '/mnt/f/OpenASH2605'
cands = sorted(glob.glob(ROOT + '/full_v53*/model.pt') + glob.glob(ROOT + '/scale_v53dm*/model.pt')
               + glob.glob('/mnt/e/OpenASH_loom/*/model.pt'))
print('%-44s %-10s %s' % ('checkpoint', '初始化', 'h0-h2 的 kv_loga（第 0 层）'))
rows = []
for p in cands:
    name = os.path.basename(os.path.dirname(p))
    if 'CORRUPT' in name or 'v53dmg' in name or name.endswith('t1024') is None:
        pass
    try:
        sd = torch.load(p, map_location='cpu', weights_only=True)
    except Exception as e:
        print('%-44s LOAD-FAIL %s' % (name, repr(e)[:60]))
        continue
    k = 'decoder_layers.0.self_attention_linear.kv_loga'
    if k not in sd:
        continue
    v = sd[k][:3].tolist()
    spread = (max(v) - min(v)) > 0.05
    kind = '散布(生效)' if spread else '统一(未生效)'
    rows.append((name, kind, v))
    print('%-44s %-10s %s' % (name, kind, ' '.join('%+.3f' % x for x in v)))
