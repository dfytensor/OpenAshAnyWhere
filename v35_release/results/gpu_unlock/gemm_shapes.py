# -*- coding: utf-8 -*-
"""gemm_shapes.py (temp) - bf16 / tf32 / fp32 GEMM throughput at the TRAINING step's real matrix shapes (tokens x in x out),
so the unlock's per-shape effect on our workload is measured rather than inferred. usage: gemm_shapes.py <label>
"""
import json
import statistics
import sys
import time

import torch

label = sys.argv[1] if len(sys.argv) > 1 else 'run'
M = 32 * 384                                   # tokens per step (batch 32 x seq 384)
shapes = [(768, 1536, 'q/k proj'), (768, 3072, 'v/g proj'), (3072, 768, 'o proj'), (768, 768, 'square'),
          (768, 23004, 'output head'), (768, 1504, 'pkm shrink'), (1504, 512, 'pkm keys'), (768, 2048, 'ffn-like up'), (2048, 768, 'ffn-like down'),
          (768, 3072, 'M=384', 384)]
res = {'label': label, 'M': M, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
       'blas': str(torch.backends.cuda.preferred_blas_library()), 'bf16_reduced_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
print('%s | M=%d | torch %s cuda %s | blas backend %s | tf32=%s' % (label, M, res['torch'], res['cuda'], res['blas'], res['tf32_matmul']))
for sh in shapes:
    k, n = sh[0], sh[1]
    m = sh[3] if len(sh) > 3 else M
    name = sh[2]
    out = {}
    for dt_name, dt, tf32 in (('bf16', torch.bfloat16, False), ('fp32', torch.float32, False), ('tf32', torch.float32, True)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        a = torch.randn(m, k, device='cuda', dtype=dt)
        b = torch.randn(n, k, device='cuda', dtype=dt).t()
        for _ in range(5):
            a @ b
        torch.cuda.synchronize()
        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            for _ in range(30):
                a @ b
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) / 30)
        out[dt_name] = round(2 * m * n * k / statistics.median(ts) / 1e12, 1)
        out[dt_name + '_us'] = round(statistics.median(ts) * 1e6, 1)
        del a, b
    torch.backends.cuda.matmul.allow_tf32 = False
    res['%dx%dx%d %s' % (m, k, n, name)] = out
    print('  M%-5d K%-5d N%-5d %-12s bf16 %7.1f TF (%6.1f us) | tf32 %7.1f TF | fp32 %6.1f TF' % (
        m, k, n, name, out['bf16'], out['bf16_us'], out['tf32'], out['fp32']))
p = '/mnt/f/nvuu_kit/ab/gemmshapes_%s.json' % label
json.dump(res, open(p, 'w'), indent=1)
print('saved', p)
