# -*- coding: utf-8 -*-
"""audit_dye3_causality.py — 对已训练的 full_v53dye3_80k/model.pt 做独立逐位因果性与零未来泄露审计（只读，GPU 约 15 秒）。"""
import sys
import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build
from fastdata import load_stream

stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()

torch.manual_seed(2024)
m = build('v53dye3').cuda()
m.load_state_dict(torch.load('/mnt/e/OpenASH_loom/full_v53dye3_80k/model.pt', map_location='cpu', weights_only=True), strict=True)
m.eval()

s0 = stream[10000:10512].clone()
s1 = stream[30000:30512].clone()
s2 = stream[50000:50512].clone(); s2[320:352] = s2[40:72]
s3 = stream[70000:70512].clone(); s3[320:352] = s3[40:72]
ids = torch.stack([s0, s1, s2, s3]).cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)

with torch.no_grad(), AC:
    lg_orig, _ = m(ids)

cuts = [1, 2, 3, 4, 64, 128, 320, 325, 340, 450]
ok = True
for c in cuts:
    ids_a = ids.clone()
    ids_a[:, c:] = (ids_a[:, c:] + 137) % 23000 + 1
    ids_b = ids.clone()
    ids_b[:, c] = (ids_b[:, c] + 503) % 23000 + 1
    with torch.no_grad(), AC:
        lg_a, _ = m(ids_a)
        lg_b, _ = m(ids_b)
    eq_a = torch.equal(lg_orig[:, :c], lg_a[:, :c])
    eq_b = torch.equal(lg_orig[:, :c], lg_b[:, :c])
    da = (lg_orig[:, :c].float() - lg_a[:, :c].float()).abs().max().item()
    db = (lg_orig[:, :c].float() - lg_b[:, :c].float()).abs().max().item()
    changed_c = not torch.equal(lg_orig[:, c], lg_b[:, c])
    step_ok = eq_a and eq_b and changed_c
    ok &= step_ok
    print('cut c=%3d | 篡改[c:] 前[:c]逐位相等 %s (|Δ|max %.1e) | 仅篡改[c] 前[:c]逐位相等 %s (|Δ|max %.1e) | 位置c自身改变 %s → %s' % (
        c, eq_a, da, eq_b, db, changed_c, 'PASS' if step_ok else 'FAIL'))

print('DYE3 CAUSALITY AUDIT: %s' % ('PASS (ZERO FUTURE LEAKAGE)' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
