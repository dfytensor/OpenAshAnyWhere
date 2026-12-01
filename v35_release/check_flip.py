# -*- coding: utf-8 -*-
"""check_flip.py — 核实：(1) 重建文件的哈希是否等于原始记录；(2) 坏文件里被翻转的两个 token 是什么、是否越界；
(3) 好坏两个文件的全部 token 是否有效（0 <= id < VOC）"""
import hashlib
import json
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BAD = '/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt'
GOOD = '/mnt/e/OpenASH_loom/fastdata_rebuild/stream_c25cb8320d35846f.pt'
OLD_IDX = json.load(open('/mnt/e/OpenASH_loom/fastdata/index.json', encoding='utf-8'))
NEW_IDX = json.load(open('/mnt/e/OpenASH_loom/fastdata_rebuild/index.json', encoding='utf-8'))
key = '/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt'
print('recorded hash of the ORIGINAL build (2026-11-29):', OLD_IDX[key]['flat_sha256'])
print('recorded hash of the REBUILD      (2026-12-01):', NEW_IDX[key]['flat_sha256'])
print('rebuild reproduces the original build exactly:', OLD_IDX[key]['flat_sha256'] == NEW_IDX[key]['flat_sha256'])

VOC = 23004
sb = torch.load(BAD, map_location='cpu', weights_only=True)      # 绕过 fastdata 的门，只为取证
sg = torch.load(GOOD, map_location='cpu', weights_only=True)
print('shapes', tuple(sb.shape), tuple(sg.shape), '| dtypes', sb.dtype, sg.dtype)
neq = (sb != sg).nonzero().flatten()
print('differing token indices:', neq.tolist())
for i in neq.tolist():
    print('  token[%d]: bad id = %d | good id = %d | %s' % (i, int(sb[i]), int(sg[i]), 'OUT OF VOCAB' if not (0 <= int(sb[i]) < VOC) else 'valid'))
    lo = max(0, i - 4)
    print('     good context ids  :', sg[lo:i + 5].tolist())
    print('     bad  context ids  :', sb[lo:i + 5].tolist())
bad_n = int(((sb < 0) | (sb >= VOC)).sum())
good_n = int(((sg < 0) | (sg >= VOC)).sum())
print('invalid tokens: bad file %d | good file %d (vocab %d)' % (bad_n, good_n, VOC))
print('bad file is in the training portion (not the 200k val tail): %s' % all(int(i) < sb.numel() - 200000 for i in neq.tolist()))
h = hashlib.sha256()
h.update(sg.contiguous().numpy())
print('raw tensor sha256 of the rebuilt stream:', h.hexdigest())
