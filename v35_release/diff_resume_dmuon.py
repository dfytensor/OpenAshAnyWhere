# -*- coding: utf-8 -*-
"""diff_resume_dmuon.py — DMuon 续训等价测试里"日志逐步相同但权重不逐位相同"：差在哪些张量、多大、属于 Muon 组还是 AdamW 组"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/optim_test'
a = torch.load(T + '/dm_a/model.pt', map_location='cpu', weights_only=True)
b = torch.load(T + '/dm_b/model.pt', map_location='cpu', weights_only=True)
torch.manual_seed(2024)
from train_ab import build
from dmuon_single import default_muon_predicate
m = build('v53dmp')
muon = {n for n, p in m.named_parameters() if default_muon_predicate(n, p)}
del m
rows = []
for k in a:
    d = (a[k].float() - b[k].float()).abs()
    nd = int((a[k] != b[k]).sum())
    if nd:
        rows.append((d.max().item(), nd, a[k].numel(), k in muon, k))
rows.sort(reverse=True)
print('tensors differing: %d of %d | Muon-group: %d | AdamW-group: %d' % (
    len(rows), len(a), sum(1 for r in rows if r[3]), sum(1 for r in rows if not r[3])))
print('%-6s %-12s %-10s %-9s %s' % ('muon', 'max|Δ|', 'n_diff', 'n_elem', 'tensor'))
for mx, nd, ne, is_muon, k in rows[:14]:
    print('%-6s %-12.3e %-10d %-9d %s' % ('Y' if is_muon else 'N', mx, nd, ne, k))
if rows:
    worst = rows[0]
    k = worst[4]
    ref = a[k].float().abs().max().item()
    print('largest |Δ| = %.3e relative to the tensor max |w| = %.3f -> %.2e' % (worst[0], ref, worst[0] / max(ref, 1e-12)))
    idx = (a[k] != b[k]).nonzero()[:5].tolist()
    for i in idx:
        t = tuple(i)
        print('   %s%s: %.9g vs %.9g' % (k, t, a[k][t].item(), b[k][t].item()))
