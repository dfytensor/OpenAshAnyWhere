# -*- coding: utf-8 -*-
"""test_fused_decay_ops.py — fused_decay_ops（DecayScanFn 反向的 TF3 路径）对原实现（小形状，约 40 秒）。
   前向不受开关影响，应逐位相同；梯度逐项比较：逐位相同率、最大差、相对 L2；并检查重复反向的确定性。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import triton_ops as tops                                      # noqa: E402
import fused_decay_ops as FDO                                  # noqa: E402

assert tops.TRITON_OK and FDO.TRITON_OK, 'needs CUDA + Triton'
DEV = 'cuda'
torch.manual_seed(0)
allok = True
print('%-34s | %-10s | %s' % ('形状', '前向', '梯度：逐位相同率 / 相对 L2'))
for (B, DH, S, H, dt, use_state) in ((2, 16, 100, 8, torch.float32, False), (2, 16, 100, 8, torch.float32, True),
                                     (3, 96, 384, 8, torch.bfloat16, False), (2, 96, 384, 8, torch.float32, True),
                                     (1, 32, 13, 4, torch.float32, False), (2, 96, 387, 8, torch.float32, False)):
    tops._FUSE3 = False
    c = (torch.randn(B, DH, S, H, device=DEV) * 2).to(dt)
    v = torch.randn(DH * H, device=DEV) * 0.5          # 模型里是一维（ numel = DH·H）
    b = torch.randn(DH * H, device=DEV) * 0.5
    st = torch.randn(B, DH, 1, H, device=DEV) if use_state else None
    def call(ls):
        it = iter(ls)
        c_, v_, b_ = next(it), next(it), next(it)
        return tops.DecayScanFn.apply(c_, next(it) if use_state else None, v_, b_)
    tops._FUSE3 = False
    leaves = [t.detach().clone().requires_grad_() for t in ([c, v, b] + ([st] if use_state else []))]
    e_ref = call(leaves)
    g = torch.randn_like(e_ref)
    gr = torch.autograd.grad(e_ref, leaves, g)
    tops._FUSE3 = True
    leaves2 = [t.detach().clone().requires_grad_() for t in leaves]
    e_new = call(leaves2)
    gn = torch.autograd.grad(e_new, leaves2, g)
    gn2 = torch.autograd.grad(call(leaves2), leaves2, g)
    fw_same = torch.equal(e_ref, e_new)
    det = all(torch.equal(a, bb) for a, bb in zip(gn, gn2))
    parts, ok = [], fw_same and det
    for name, a, bb in zip(['gc', 'gv', 'gb'] + (['gs'] if use_state else []), gn, gr):
        a, bb = a.float(), bb.float()
        eq = (a == bb).float().mean().item()
        rel = ((a - bb).norm() / bb.norm().clamp_min(1e-30)).item()
        mx = (a - bb).abs().max().item()
        good = rel < 1e-5
        ok &= good
        parts.append('%s %.4f%% / %.1e (max %.1e)' % (name, eq * 100, rel, mx))
    allok &= ok
    print('B%d DH%d S%d H%d %s state=%s | %s | %s | %s' % (
        B, DH, S, H, str(dt).replace('torch.', ''), use_state, '逐位相同' if fw_same else 'DIFFERS', ' ; '.join(parts), 'PASS' if ok else 'FAIL'))
print('FUSED DECAY OPS TEST %s' % ('PASS' if allok else 'FAIL'))
sys.exit(0 if allok else 1)
