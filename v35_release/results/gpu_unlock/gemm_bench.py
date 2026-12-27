# -*- coding: utf-8 -*-
"""gemm_bench.py (temp) - direct tensor-throughput probe for the GPU-unlock A/B (added 2026-12-27, still before any result).

Answers one question separately from "does our training get faster": did the tensor rate cap actually lift?
cuBLAS square GEMMs (8192^3) on the GPU, 5 samples x 20 iterations each, median TFLOPS.
The unlock (when active) roughly doubles the instruction rate of the tensor paths that accumulate in FP32
(bf16 / fp16 / tf32 inputs); plain FP32 is the control and must not move.
usage (inside WSL, repo venv): wsl_venv/bin/python gemm_bench.py <label>
   -> prints one line per precision and appends /mnt/f/nvuu_kit/ab/gemm_<label>.json
"""
import json
import statistics
import sys
import time

import torch

label = sys.argv[1] if len(sys.argv) > 1 else 'run'
n = 8192
res = {'label': label, 'gpu': torch.cuda.get_device_name(0), 'n': n, 'torch': torch.__version__,
       'driver_cuda': torch.version.cuda}
print('%s | %s | torch %s | cuda %s | n=%d' % (label, res['gpu'], res['torch'], res['driver_cuda'], n), flush=True)
for name, dt, tf32 in (('bf16', torch.bfloat16, False), ('fp16', torch.float16, False),
                       ('tf32', torch.float32, True), ('fp32', torch.float32, False)):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    a = torch.randn(n, n, device='cuda', dtype=dt)
    b = torch.randn(n, n, device='cuda', dtype=dt)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    out = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(20):
            a @ b
        torch.cuda.synchronize()
        out.append(2 * n ** 3 * 20 / (time.perf_counter() - t0) / 1e12)
    med, lo, hi = statistics.median(out), min(out), max(out)
    res[name] = {'median_tflops': round(med, 2), 'min': round(lo, 2), 'max': round(hi, 2), 'fp32_accum': True}
    print('%-5s %8.2f TFLOPS (min %.2f, max %.2f)' % (name, med, lo, hi), flush=True)
    del a, b
torch.backends.cuda.matmul.allow_tf32 = False
p = '/mnt/f/nvuu_kit/ab/gemm_%s.json' % label
json.dump(res, open(p, 'w'), indent=1)
print('saved', p)
