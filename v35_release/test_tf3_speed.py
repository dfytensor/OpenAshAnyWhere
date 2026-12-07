# -*- coding: utf-8 -*-
"""test_tf3_speed.py — 第四批 TF3（衰减最大值扫描的反向重写 + MoE 全选中快路径，OPENASH_TRITON_FUSE3）在完整模型（v53dmk，bs32×384）上的验证。
   GPU 空闲时约 5 分钟。前提：四个加速开关 + OPENASH_TRITON_FUSE2=1（与 NOPE-1 两条臂相同的数值路径，记作 G3）。
   两种配置（同一进程、同一批数据、同一份权重；融合 AdamW、交叉熵分块 1024 / 4096 与训练链相同）：
     G3          现状
     G3 + tf3    衰减扫描反向改用 fused_decay_ops，MoE 走全选中快路径（两个开关在脚本内一起切换）
   1. 前向 loss 逐位相同（TF3 只改反向与梯度的加法结合顺序）
   2. 梯度：TF3 对 G3 的相对 L2 偏差
   3. 耗时：两种配置交替各 8 轮 × 4 步（完整训练步），取第 2–8 轮的中位数
   4. 300 步配对训练：两种配置各自从同一份权重出发，末 100 步平均 loss
"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import triton_ops as tops                                          # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
T0 = time.time()
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
m.ce_chunk = 1024
O._CE_BWD_CHUNK = 4096
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
batch = torch.stack([stream[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
X, Y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
del batch
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CFG = {'G3': False, 'G3+tf3': True}


def set_cfg(name):
    tops._FUSE3 = CFG[name]
    O._FUSE3 = CFG[name]


def grads(name):
    set_cfg(name)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.cuda.synchronize()
    return loss.item(), {n: p.grad.detach().clone() for n, p in named if p.grad is not None}


res = {k: grads(k) for k in CFG}
print('=== 1. 前向 loss ===')
print('   G3 %.7f | G3+tf3 %.7f | 逐位相同：%s' % (res['G3'][0], res['G3+tf3'][0], res['G3'][0] == res['G3+tf3'][0]))
print('=== 2. 梯度（G3+tf3 对 G3）===')
g0 = res['G3'][1]
rel = sorted(((res['G3+tf3'][1][n].float() - g0[n].float()).norm().item() / max(g0[n].float().norm().item(), 1e-30), n) for n in g0)
v = [r[0] for r in rel]
big = [r[0] for r in rel if g0[r[1]].float().norm().item() > 1e-2]
nd = sum(1 for r in rel if r[0] > 0)
print('   %d 个张量：有差别的 %d 个 | 中位数 %.2e | 90 分位 %.2e | 最大 %.2e (%s) | |g| > 1e-2 的 %d 个：中位数 %.2e，最大 %.2e' % (
    len(rel), nd, v[len(v) // 2], v[int(len(v) * 0.9)], rel[-1][0], rel[-1][1], len(big), big[len(big) // 2], big[-1]))
print('   差别最大的 6 个：%s' % '; '.join('%.1e %s' % r for r in rel[-6:][::-1]))
del res
torch.cuda.empty_cache()


def run(name, n=4):
    set_cfg(name)
    for _ in range(n):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
for k in CFG:
    run(k, 3)
torch.cuda.synchronize()
times = {k: [] for k in CFG}
for r in range(8):
    for k in CFG:
        t = time.time()
        run(k, 4)
        torch.cuda.synchronize()
        times[k].append((time.time() - t) / 4 * 1e3)
med = {k: sorted(v[1:])[3] for k, v in times.items()}
print()
print('=== 3. 完整训练步耗时（bs32×384 = 12288 token；第 2–8 轮中位数）===')
for k in CFG:
    print('   %-8s %6.1f ms  每轮 %.1f–%.1f ms' % (k, med[k], min(times[k][1:]), max(times[k][1:])))
print('   TF3：(%+.1f ms，%+.1f%%)' % (med['G3+tf3'] - med['G3'], (med['G3+tf3'] / med['G3'] - 1) * 100))

sd0 = {k: x.detach().clone() for k, x in m.state_dict().items()}
batches = []
for i in range(300):
    s0 = 50000 + i * 32 * 500
    w_ = torch.stack([stream[s:s + 385] for s in range(s0, s0 + 32 * 500, 500)]).to(DEV)
    batches.append((w_[:, :-1].contiguous(), w_[:, 1:].contiguous()))
del stream
log_t = '[%5.1fs] 300 个批次就绪' % (time.time() - T0)
print()
print(log_t)
print('=== 4. 300 步配对训练（同一份初始权重，每步同一批数据，lr 3e-4 恒定）===')
L = {}
for k in CFG:
    m.load_state_dict(sd0)
    o_ = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    set_cfg(k)
    ls = []
    for Xb, Yb in batches:
        o_.zero_grad(set_to_none=True)
        with AC:
            loss, _ = m.forward_loss(Xb, Yb, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o_.step()
        ls.append(loss.item())
    del o_
    L[k] = ls
    print('   %-8s loss @1 %.4f | @100 %.4f | @200 %.4f | @300 %.4f | 末 100 步均值 %.5f' % (
        k, ls[0], ls[99], ls[199], ls[299], statistics.mean(ls[200:])))
d = [a - b for a, b in zip(L['G3'], L['G3+tf3'])]
print('   (G3+tf3) − G3：末 100 步 |Δ| 均值 %.4f，带符号均值 %+.5f；逐步 |Δ| 的中位数 %.4f、最大 %.4f' % (
    statistics.mean(abs(x) for x in d[200:]), -statistics.mean(d[200:]), statistics.median(abs(x) for x in d), max(abs(x) for x in d)))
print('峰值显存 %.2f GB | 总耗时 %.0fs' % (torch.cuda.max_memory_allocated() / 1e9, time.time() - T0))
print('TF3 SPEED TEST DONE')
