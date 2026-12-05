# -*- coding: utf-8 -*-
"""test_fused_step.py — v5.3-TF（Triton 融合）+ v5.3-CEB（交叉熵 bf16 反向）在完整模型（v53dmp，bs32×384）上的发射前验证
   GPU 空闲时约 3 分钟。三种配置（同一进程、同一批数据、同一份权重）：
     A = 默认路径                     B = 仅交叉熵 bf16 反向                C = 交叉熵 bf16 反向 + Triton 融合
   1. 前向 loss：A 对 B 应逐位相同（只改反向）；C 对 B 只差门控输出级的 fp32 末位（归一化与 SwiGLU 在 bf16 下逐位相同）
   2. 梯度：B、C 对 A 的全部参数梯度相对 L2 偏差（中位数 / 90 分位 / 最差）
   3. 耗时：三种配置交替各跑 8 轮 × 4 步（完整训练步：前向 + 反向 + 裁剪 + AdamW），取第 2–8 轮的中位数，抵消机器计时的漂移
   运行时须设 OPENASH_TRITON_FUSE=1（导入时才会加载 fused_norm_ops.py）；两个开关都在脚本内切换。
"""
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream
from train_ab import build
import open_ash_v3 as O

assert O._TRITON_FUSE and O._fused.TRITON_OK, 'run with OPENASH_TRITON_FUSE=1 on a CUDA machine with Triton'
assert O._CE_BF16_BWD is False, 'run without OPENASH_CE_BF16_BWD (the test flips the flag itself)'
torch.backends.cuda.matmul.allow_tf32 = True        # 与 train_ab.py 一致
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
batch = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
X, Y = batch[:, :-1], batch[:, 1:]
del batch
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CFG = {'A default': (False, False), 'B ce-bf16': (True, False), 'C ce-bf16+fused': (True, True)}


def set_cfg(name):
    O._CE_BF16_BWD, O._TRITON_FUSE = CFG[name]


def grads(name):
    set_cfg(name)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.cuda.synchronize()
    return loss.item(), {n: p.grad.detach().clone() for n, p in named if p.grad is not None}


t0 = time.time()
res = {k: grads(k) for k in CFG}
print('1) forward loss: ' + ' | '.join('%s %.7f' % (k, v[0]) for k, v in res.items()))
print('   A == B bitwise: %s | C - B = %.3e (expected: tiny, gate output stage last bits)' % (
    res['A default'][0] == res['B ce-bf16'][0], res['C ce-bf16+fused'][0] - res['B ce-bf16'][0]))
gA = res['A default'][1]
print('2) gradient relative L2 deviation vs default, over %d tensors:' % len(gA))
for k in ('B ce-bf16', 'C ce-bf16+fused'):
    rel = sorted(((res[k][1][n].float() - gA[n].float()).norm().item() / max(gA[n].float().norm().item(), 1e-30), n)
                 for n in gA)
    v = [r[0] for r in rel]
    print('   %-18s median %.2e | 90th pct %.2e | worst %.2e (%s)' % (k, v[len(v) // 2], v[int(len(v) * 0.9)], rel[-1][0], rel[-1][1]))
    print('   %-18s three worst: %s' % ('', '; '.join('%.2e %s' % r for r in rel[-3:][::-1])))
del res, gA

opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)


def run(name, n=4):
    set_cfg(name)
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
base = sorted(times['A default'][1:])[3]
print('3) full training step (AdamW, bs32; median of rounds 2-8; A: %.1f ms):' % base)
for k in CFG:
    v = sorted(times[k][1:])[3]
    print('   %-18s %6.1f ms  (%+.1f ms, %+.1f%%)' % (k, v, v - base, (v / base - 1) * 100))
print('   per-round spread of A: %.1f - %.1f ms' % (min(times['A default'][1:]), max(times['A default'][1:])))
print('peak VRAM: %.2f GB | total %.1fs' % (torch.cuda.max_memory_allocated() / 1e9, time.time() - t0))
print('FUSED STEP TEST DONE')
