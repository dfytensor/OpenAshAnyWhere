# -*- coding: utf-8 -*-
"""gemm_sustain.py (temp) - hold the default bf16 8192^3 matmul for ~5 s so nvidia-smi can sample power / clocks / throttle reasons."""
import time
import torch
n = 8192
a = torch.randn(n, n, device='cuda', dtype=torch.bfloat16)
b = torch.randn(n, n, device='cuda', dtype=torch.bfloat16)
for _ in range(3):
    a @ b
torch.cuda.synchronize()
t0 = time.time()
it = 0
while time.time() - t0 < 5.0:
    a @ b
    it += 1
    if it % 8 == 0:
        torch.cuda.synchronize()
torch.cuda.synchronize()
print('bf16 8192^3 sustained %.1f s: %d matmuls, %.1f TFLOPS' % (time.time() - t0, it, 2 * n ** 3 * it / (time.time() - t0) / 1e12))
