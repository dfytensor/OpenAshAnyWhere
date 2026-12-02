# -*- coding: utf-8 -*-
"""gpu_launch_bench.py — GPU 发射开销微基准（与训练并行也安全：显存 < 100 MB，耗时 < 10 s）
   1) 逐次发射并等待的微小 kernel（latency）：每次 launch + sync 的微秒数
   2) 连续发射不等待的微小 kernel（throughput）：每次 launch 的微秒数
   3) 一次中等 matmul 的耗时（受并行训练分时影响，仅作参考）
   在 Windows 原生栈与 WSL 各跑一次，二者之差 = WSL GPU 半虚拟化通道的额外开销。
"""
import sys
import time

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
assert torch.cuda.is_available()
x = torch.ones(16, device='cuda')
torch.cuda.synchronize()
N = 2000
# warmup
for _ in range(200):
    x.add_(1)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    x.add_(1)
    torch.cuda.synchronize()
lat = (time.perf_counter() - t0) / N * 1e6
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    x.add_(1)
torch.cuda.synchronize()
thr = (time.perf_counter() - t0) / N * 1e6
a = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
for _ in range(3):
    c = a @ b
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(20):
    c = a @ b
torch.cuda.synchronize()
mm = (time.perf_counter() - t0) / 20 * 1e3
print('%-8s launch+sync %.1f us | launch-only %.2f us | matmul 4096^3 bf16 %.2f ms | torch %s | %s' % (
    sys.argv[1] if len(sys.argv) > 1 else '?', lat, thr, mm, torch.__version__, torch.cuda.get_device_name(0)))
