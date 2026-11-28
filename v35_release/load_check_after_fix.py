# -*- coding: utf-8 -*-
"""load_check_after_fix.py — 修复后所有 DMDA 系 checkpoint 的加载检查（missing/unexpected 必须为 0）"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build

R = '/mnt/f/OpenASH2605/'
E = '/mnt/e/OpenASH_loom/'
CK = [('dm_v2@40k', 'v53dm', R + 'full_v53dm_v2_40k/model.pt'),
      ('dme@40k(CORRUPT)', 'v53dme', R + 'full_v53dme_40k_CORRUPT_o_read_L3/model.pt'),
      ('dme@80k', 'v53dme_ns', R + 'full_v53dme_80k/model.pt'),
      ('dme@80k via v53dme', 'v53dme', R + 'full_v53dme_80k/model.pt'),
      ('dme_t1024', 'v53dme_ns', R + 'full_v53dme_40k_t1024/model.pt'),
      ('dms@40k', 'v53dms', R + 'full_v53dms_40k/model.pt'),
      ('dms@80k', 'v53dms', R + 'full_v53dms_80k/model.pt'),
      ('dmh@40k', 'v53dmh', R + 'full_v53dmh_40k/model.pt'),
      ('dmh@80k', 'v53dmh', R + 'full_v53dmh_80k/model.pt'),
      ('dml@80k', 'v53dml', E + 'full_v53dml_80k/model.pt'),
      ('dmq@80k', 'v53dmq', E + 'full_v53dmq_80k/model.pt'),
      ('dms-bs16x2', 'v53dms', E + 'full_v53dms_40k_bs16x2/model.pt')]
bad = 0
for tag, arch, path in CK:
    torch.manual_seed(2024)
    m = build(arch)
    try:
        ret = m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
        ok = len(ret.missing_keys) == 0 and len(ret.unexpected_keys) == 0
        bad += (not ok)
        print('%-20s arch=%-10s missing=%d unexpected=%d %s' % (
            tag, arch, len(ret.missing_keys), len(ret.unexpected_keys), 'OK' if ok else '!!'))
    except Exception as e:
        bad += 1
        print('%-20s arch=%-10s LOAD ERROR %s' % (tag, arch, repr(e)[:80]))
    del m
print('load check: %d/%d clean' % (len(CK) - bad, len(CK)))
