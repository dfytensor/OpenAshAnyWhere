# -*- coding: utf-8 -*-
"""test_tf2_speed.py — 第三批压耗时在完整模型（v53dmk，bs32×384）上的验证。GPU 空闲时约 7 分钟。
   前提：四个加速开关全开（OPENASH_CE_BF16_BWD / TRITON_FUSE / FLA_BF16_IN / CE_BF16_GEMM）且 OPENASH_TRITON_FUSE2=1
   （导入时才加载 fused_hot_ops）。四种配置（同一进程、同一批数据、同一份权重；allow_tf32 与 train_ab.py 一致）：
     F                 第二批加速后的现状（前向块 256、反向块 1024、普通 AdamW、无第三批融合）
     G1                F + 融合 AdamW（train_ab.py --fused_adam）
     G2                G1 + 交叉熵前向块 1024（OPENASH_CE_FWD_CHUNK）、反向块 4096（OPENASH_CE_BWD_CHUNK）
     G3                G2 + 第三批融合（读出混合 + 门控 RMS 一个 kernel；每层共享一次 bf16 输入转换）
   1. 前向 loss：G1 对 F 逐位相同（只改优化器）；G2 对 F 只差 loss 标量的末位（分块求和顺序）；G3 对 G2 差 fp32 末位
   2. 梯度：G1、G2 对 F 逐位相同（反向不依赖 loss 标量）；G3 对 F 的相对 L2 偏差（bf16 舍入量级）
   3. 耗时：四种配置交替各 8 轮 × 4 步（完整训练步），取第 2–8 轮的中位数
   4. 300 步配对训练：F 与 G3 各自从同一份权重出发，末 100 步平均 loss
"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import fused_hot_ops as FH                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2 and FH.TRITON_OK
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
T0 = time.time()


def log(*a):
    print('[%5.1fs]' % (time.time() - T0), *a, flush=True)


torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
batch = torch.stack([stream[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
X, Y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CFG = {   # fused_adam, ce_fwd_chunk, ce_bwd_chunk, tf2
    'F': (False, 256, 1024, False),
    'G1 fused-adam': (True, 256, 1024, False),
    'G2 +ce-chunks': (True, 1024, 4096, False),
    'G3 +tf2': (True, 1024, 4096, True),
}
opts = {False: torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01),
        True: torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)}
CUR = {'fa': False}


def set_cfg(name):
    fa, fc, bc, tf2 = CFG[name]
    O._TRITON_FUSE2, O._CE_BWD_CHUNK, m.ce_chunk, CUR['fa'] = tf2, bc, fc, fa


def grads(name):
    set_cfg(name)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.cuda.synchronize()
    return loss.item(), {n: p.grad.detach().clone() for n, p in named if p.grad is not None}


def same(a, b):
    return all(torch.equal(a[n], b[n]) for n in a) and a.keys() == b.keys()


def rel_stats(ga, gb):
    rel = sorted(((gb[n].float() - ga[n].float()).norm().item() / max(ga[n].float().norm().item(), 1e-30), n) for n in ga)
    v = [r[0] for r in rel]
    big = [r[0] for r in rel if ga[r[1]].float().norm().item() > 1e-2]
    return ('全部张量：中位数 %.2e | 90 分位 %.2e | 最大 %.2e (%s)；|g| > 1e-2 的 %d 个：中位数 %.2e，最大 %.2e'
            % (v[len(v) // 2], v[int(len(v) * 0.9)], rel[-1][0], rel[-1][1], len(big), big[len(big) // 2], big[-1]))


res = {k: grads(k) for k in CFG}
print('=== 1. 前向 loss ===')
print('   ' + ' | '.join('%s %.7f' % (k, v[0]) for k, v in res.items()))
print('   G1 == F bitwise: %s | G2 - F = %+.3e | G3 - G2 = %+.3e' % (
    res['G1 fused-adam'][0] == res['F'][0], res['G2 +ce-chunks'][0] - res['F'][0], res['G3 +tf2'][0] - res['G2 +ce-chunks'][0]))
print('=== 2. 梯度 ===')
gF = res['F'][1]
print('   G1 对 F 逐位相同：%s | G2 对 F 逐位相同：%s（反向块变大后 bf16 矩阵乘的分块不同，梯度差 bf16 末位）' % (same(res['G1 fused-adam'][1], gF), same(res['G2 +ce-chunks'][1], gF)))
print('   G2 对 F 的相对 L2 偏差 — %s' % rel_stats(gF, res['G2 +ce-chunks'][1]))
print('   G3 对 F 的相对 L2 偏差 — %s' % rel_stats(gF, res['G3 +tf2'][1]))
del res
torch.cuda.empty_cache()


def run(name, n=4):
    set_cfg(name)
    opt = opts[CUR['fa']]
    for _ in range(n):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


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
print('=== 3. 完整训练步耗时（AdamW，bs32×384 = 12288 token；第 2–8 轮的中位数）===')
prev = None
for k in CFG:
    print('   %-14s %6.1f ms  (%+.1f ms vs F，%+.1f%%%s)  每轮 %.1f–%.1f ms' % (
        k, med[k], med[k] - med['F'], (med[k] / med['F'] - 1) * 100,
        '' if prev is None else '；%+.1f ms vs 上一列' % (med[k] - prev), min(times[k][1:]), max(times[k][1:])))
    prev = med[k]
print('   对 GDN（2026-12-06 的同进程交替计时 129.1 ms）：F %.2f× → G3 %.2f×' % (med['F'] / 129.1, med['G3 +tf2'] / 129.1))

sd0 = {k: v.detach().clone() for k, v in m.state_dict().items()}
batches = []
for i in range(300):
    s0 = 50000 + i * 32 * 500
    w_ = torch.stack([stream[s:s + 385] for s in range(s0, s0 + 32 * 500, 500)]).to(DEV)
    batches.append((w_[:, :-1].contiguous(), w_[:, 1:].contiguous()))
log('300 个批次就绪')


def train300(name):
    m.load_state_dict(sd0)
    fa, fc, bc, tf2 = CFG[name]
    o_ = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=fa)
    set_cfg(name)
    losses = []
    for Xb, Yb in batches:
        o_.zero_grad(set_to_none=True)
        with AC:
            loss, _ = m.forward_loss(Xb, Yb, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o_.step()
        losses.append(loss.item())
    del o_
    return losses


print()
print('=== 4. 300 步配对训练（同一份初始权重，每步同一批数据，lr 3e-4 恒定）===')
L = {k: train300(k) for k in ('F', 'G3 +tf2')}
for k, v in L.items():
    print('   %-8s loss @1 %.4f | @100 %.4f | @200 %.4f | @300 %.4f | 末 100 步均值 %.5f' % (
        k, v[0], v[99], v[199], v[299], statistics.mean(v[200:])))
d = [a - b for a, b in zip(L['F'], L['G3 +tf2'])]
print('   G3 − F：末 100 步 |Δ| 均值 %.4f，带符号均值 %+.5f；逐步 |Δ| 的中位数 %.4f、最大 %.4f' % (
    statistics.mean(abs(x) for x in d[200:]), statistics.mean(d[200:]), statistics.median(abs(x) for x in d), max(abs(x) for x in d)))
print('峰值显存 %.2f GB | 总耗时 %.0fs' % (torch.cuda.max_memory_allocated() / 1e9, time.time() - T0))
print('TF2 SPEED TEST DONE')
