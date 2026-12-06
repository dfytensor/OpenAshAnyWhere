# -*- coding: utf-8 -*-
"""test_fused_step.py — 两个加速项在完整模型（v53dmk，bs32×384）上的发射前验证。GPU 空闲时约 3.5 分钟。
   四种配置（同一进程、同一批数据、同一份权重）：
     A = 默认路径
     B = 仅交叉熵 bf16 反向（v5.3-CEB）
     C = B + 三条逐元素链的 Triton 融合（v5.3-TF：RMSNorm / 门控输出级 / SwiGLU）
     D = C + FLA 输入打包的融合内核（v5.4-FP，fla_pack.py）
   1. 前向 loss：A 对 B 逐位相同（只改反向）；C、D 对 B 只差末位
   2. 梯度：B、C、D 对 A 的全部参数梯度相对 L2 偏差（中位数 / 90 分位 / 最差）
   3. 耗时：四种配置交替各跑 8 轮 × 4 步（完整训练步：前向 + 反向 + 裁剪 + AdamW），取第 2–8 轮的中位数，抵消机器计时的漂移
   运行时须设 OPENASH_TRITON_FUSE=1（导入时才会加载 fused_norm_ops / fla_pack）；开关都在脚本内切换。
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
assert hasattr(O, '_FUSE_FLAPACK') and O._fpack.TRITON_OK, 'open_ash_v3.py must carry the v5.4-FP patch'
assert O._CE_BF16_BWD is False, 'run without OPENASH_CE_BF16_BWD (the test flips the flags itself)'
torch.backends.cuda.matmul.allow_tf32 = True        # 与 train_ab.py 一致
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
batch = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
X, Y = batch[:, :-1], batch[:, 1:]
del batch
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CFG = {
    'A default': (False, False, False),
    'B ce-bf16': (True, False, False),
    'C ce+fused': (True, True, False),
    'D C+flapack': (True, True, True),
}


def set_cfg(name):
    O._CE_BF16_BWD, O._TRITON_FUSE, O._FUSE_FLAPACK = CFG[name]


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
print('   A == B bitwise: %s | C - B = %.3e | D - C = %.3e (expected: tiny, last bits)' % (
    res['A default'][0] == res['B ce-bf16'][0], res['C ce+fused'][0] - res['B ce-bf16'][0], res['D C+flapack'][0] - res['C ce+fused'][0]))
gA = res['A default'][1]
print('2) gradient relative L2 deviation vs default, over %d tensors:' % len(gA))
for k in ('B ce-bf16', 'C ce+fused', 'D C+flapack'):
    rel = sorted(((res[k][1][n].float() - gA[n].float()).norm().item() / max(gA[n].float().norm().item(), 1e-30), n) for n in gA)
    v = [r[0] for r in rel]
    print('   %-12s median %.2e | 90th pct %.2e | worst %.2e (%s)' % (k, v[len(v) // 2], v[int(len(v) * 0.9)], rel[-1][0], rel[-1][1]))
gC = res['C ce+fused'][1]
relDC = sorted(((res['D C+flapack'][1][n].float() - gC[n].float()).norm().item() / max(gC[n].float().norm().item(), 1e-30), n) for n in gC)
vDC = [r[0] for r in relDC]
print('   flapack alone (D vs C): median %.2e | 90th pct %.2e | worst %.2e (%s)' % (
    vDC[len(vDC) // 2], vDC[int(len(vDC) * 0.9)], relDC[-1][0], relDC[-1][1]))
print('   five tensors most affected by flapack: ' + '; '.join('%.1e %s' % r for r in relDC[-5:][::-1]))
del res, gA, gC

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
prev = base
for k in CFG:
    v = sorted(times[k][1:])[3]
    print('   %-12s %6.1f ms  (%+.1f ms vs A, %+.1f%%; %+.1f ms vs previous column)' % (k, v, v - base, (v / base - 1) * 100, v - prev))
    prev = v
print('   per-round spread of A: %.1f - %.1f ms | of D: %.1f - %.1f ms' % (
    min(times['A default'][1:]), max(times['A default'][1:]), min(times['D C+flapack'][1:]), max(times['D C+flapack'][1:])))
print('peak VRAM: %.2f GB | total %.1fs' % (torch.cuda.max_memory_allocated() / 1e9, time.time() - t0))
print('FUSED STEP TEST DONE')
