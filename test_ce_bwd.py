# -*- coding: utf-8 -*-
"""test_ce_bwd.py — v5.3-CEB（交叉熵反向的 bf16 路径）的数值对照与耗时（GPU 空闲时约 2 分钟）
   1. 前向 loss 逐位相同（只改反向）
   2. 全部参数的梯度：默认路径（fp32 矩阵乘）对 bf16 路径——每个张量的相对 L2 偏差 ||Δg|| / ||g||，最差者与中位数
   3. 耗时：完整训练步（前向 + 反向 + 裁剪 + AdamW.step）两种路径各 12 次
"""
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream
from train_ab import build
import open_ash_v3 as O

assert O._CE_BF16_BWD is False, 'run without OPENASH_CE_BF16_BWD (the test flips the flag itself)'
DEV = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
batch = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
X, Y = batch[:, :-1], batch[:, 1:]
AC = torch.autocast('cuda', dtype=torch.bfloat16)


def grads(flag):
    O._CE_BF16_BWD = flag
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    return loss.item(), {n: p.grad.detach().clone() for _, p in named if p.grad is not None}


torch.cuda.synchronize(); t0 = time.time()
l_ref, g_ref = grads(False)
l_new, g_new = grads(True)
print('1) forward loss: default %.7f | bf16-bwd %.7f | bitwise equal: %s' % (l_ref, l_new, l_ref == l_new))
rel = []
for n in g_ref:
    dn = (g_new[n].float() - g_ref[n].float()).norm().item()
    rn = g_ref[n].float().norm().item()
    rel.append((dn / max(rn, 1e-30), n, rn))
rel.sort(reverse=True)
vals = sorted(r[0] for r in rel)
print('2) gradient relative L2 deviation ||Δg||/||g|| over %d tensors: median %.2e | 90th pct %.2e | worst %.2e (%s)' % (
    len(rel), vals[len(vals) // 2], vals[int(len(vals) * 0.9)], rel[0][0], rel[0][1]))
print('   five worst:')
for r in rel[:5]:
    print('     %.2e  %s  (||g|| = %.3e)' % r)
# 与"训练本身在 bf16 下带来的梯度噪声"同量级的参照：另一个随机批之间的梯度差
torch.manual_seed(7)
perm = torch.randperm(12288, device=DEV)[:12288].view(32, 384)
l_b, g_b = grads(False)
rel_b = sorted(((g_b[n].float() - g_ref[n].float()).norm().item() / max(g_ref[n].float().norm().item(), 1e-30)) for n in g_ref)
print('   reference scale - same batch, two independent backward passes in the default path: median %.2e' % rel_b[len(rel_b) // 2])

opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)


def bench(flag, iters=12):
    O._CE_BF16_BWD = flag
    for _ in range(3):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(iters):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    return (time.time() - t) / iters * 1e3


t_def = bench(False)
t_new = bench(True)
print('3) full train step (AdamW, bs32): default %.1f ms | bf16-bwd %.1f ms | %+.1f ms (%+.1f%%)' % (t_def, t_new, t_new - t_def, (t_new / t_def - 1) * 100))
print('peak VRAM: %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('CE BWD TEST DONE')
