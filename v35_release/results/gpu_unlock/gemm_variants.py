# -*- coding: utf-8 -*-
"""gemm_variants.py (temp) - which code path lets a bf16 GEMM benefit from the tensor unlock on THIS machine?
Matrix of variants (BLAS backend x reduced-precision-reduction x op/layout) at 8192^3 and at two training shapes, plus fp16 / bmm /
torch.compile(max-autotune) references. Run once per GPU state: unlocked425 now, locked425 after the power cycle.
usage (inside WSL, repo venv): wsl_venv/bin/python gemm_variants.py <label>
"""
import json
import statistics
import sys
import time

import torch

label = sys.argv[1] if len(sys.argv) > 1 else 'run'
dev = 'cuda'


def bench(fn, flops, iters=20, samples=5, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) / iters)
    return round(flops / statistics.median(ts) / 1e12, 1)


res = {'label': label, 'torch': torch.__version__, 'cuda': torch.version.cuda}
shapes = {'8192^3': (8192, 8192, 8192), 'qk_12288x1536x768': (12288, 1536, 768), 'head_12288x23004x768': (12288, 23004, 768)}
for sname, (M, N, K) in shapes.items():
    out = {}
    fl = 2 * M * N * K
    for be in ('cublas', 'cublaslt'):
        torch.backends.cuda.preferred_blas_library(be)
        for red in (True, False):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = red
            a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            bt = torch.randn(N, K, device=dev, dtype=torch.bfloat16)      # weight layout [N, K] -> a @ bt.t()   (TN, like nn.Linear)
            bnn = bt.t().contiguous()                                      # [K, N] -> a @ bnn                      (NN)
            bias = torch.randn(N, device=dev, dtype=torch.bfloat16)
            key = '%s|red=%d' % (be, red)
            out[key + '|mm_TN'] = bench(lambda: a @ bt.t(), fl)
            out[key + '|mm_NN'] = bench(lambda: a @ bnn, fl)
            out[key + '|addmm_TN'] = bench(lambda: torch.addmm(bias, a, bt.t()), fl)
            del a, bt, bnn, bias
    torch.backends.cuda.preferred_blas_library('cublas')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    a = torch.randn(M, K, device=dev, dtype=torch.float16)
    bt = torch.randn(N, K, device=dev, dtype=torch.float16)
    out['fp16|mm_TN|cublas'] = bench(lambda: a @ bt.t(), fl)
    del a, bt
    if sname == '8192^3':
        B, m, n, k = 64, 2048, 2048, 2048
        a = torch.randn(B, m, k, device=dev, dtype=torch.bfloat16)
        b = torch.randn(B, k, n, device=dev, dtype=torch.bfloat16)
        out['bf16|bmm_64x2048^3'] = bench(lambda: torch.bmm(a, b), 2 * B * m * n * k)
        del a, b
    res[sname] = out
    print('%s:' % sname, flush=True)
    for k, v in out.items():
        print('   %-36s %8.1f TF' % (k, v), flush=True)
try:
    torch._inductor.config.max_autotune_gemm = True
    f = torch.compile(lambda a, b: a @ b.t(), mode='max-autotune', dynamic=False)
    a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    bt = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    t0 = time.time()
    tf = bench(lambda: f(a, bt), 2 * 8192 ** 3, warm=5)
    res['8192^3']['bf16|torch.compile_max-autotune_TN'] = tf
    print('   %-36s %8.1f TF  (compile + measure %.0f s)' % ('torch.compile max-autotune TN', tf, time.time() - t0), flush=True)
except Exception as e:
    print('   torch.compile failed: %s' % str(e)[:200], flush=True)
p = '/mnt/f/nvuu_kit/ab/gemmvariants_%s.json' % label
json.dump(res, open(p, 'w'), indent=1)
print('saved', p)
