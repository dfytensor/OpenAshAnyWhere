"""Latency and peak-memory benchmark of the decay-max scan, Triton backend against the torch fallback.

Run from a repository root so that `fla` is imported from that tree. The same script runs against the pre-fix tree.
"""

import argparse

import torch

import fla.ops.decay_max_scan.chunk as dms
from fla.ops.decay_max_scan import chunk_decay_max_scan

# (B, T, H, D, dtype)
DENSE = [
    (4, 2048, 16, 128, torch.bfloat16),
    (8, 1024, 8, 64, torch.bfloat16),
    (8, 2048, 8, 96, torch.float32),
    (4, 4096, 64, 128, torch.bfloat16),
    (1, 8192, 96, 128, torch.bfloat16),
    (2, 8192, 16, 128, torch.bfloat16),
    (1, 16384, 16, 128, torch.bfloat16),
]
# (T, number of packed sequences, H, D)
VARLEN = [
    (2048, 4, 8, 96),
    (16384, 8, 16, 128),
]


def make_inputs(B, T, H, D, dtype, n_seq=None):
    x = torch.randn(B, T, D, H, dtype=dtype, device='cuda').requires_grad_(True)
    v = (torch.randn(D, device='cuda') * 0.05).requires_grad_(True)
    b = (torch.randn(D, device='cuda') * 0.05).requires_grad_(True)
    do = torch.rand(B, T, D, H, device='cuda')
    cu = None
    if n_seq is not None:
        cu = torch.arange(0, n_seq + 1, device='cuda', dtype=torch.long) * (T // n_seq)
    return x, v, b, cu, do


def time_fn(fn, iters, reps=5):
    # one event pair per rep, so host-side launch latency of a single call does not show up as GPU time
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best = float('inf')
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        best = min(best, start.elapsed_time(end) / iters)
    return best


def measure(B, T, H, D, dtype, n_seq, mode, triton):
    dms.TRITON_BACKEND = triton
    x, v, b, cu, do = make_inputs(B, T, H, D, dtype, n_seq)

    def run():
        if mode == 'fwd':
            with torch.no_grad():
                chunk_decay_max_scan(x=x, decay_v=v, decay_b=b, cu_seqlens=cu)
        else:
            o, _ = chunk_decay_max_scan(x=x, decay_v=v, decay_b=b, cu_seqlens=cu)
            o.backward(do)
            x.grad = v.grad = b.grad = None

    try:
        ms = time_fn(run, 20 if triton else 2, reps=5 if triton else 3)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    except torch.OutOfMemoryError:
        ms, peak = float('nan'), -1.0
    del x, v, b, cu, do
    torch.cuda.empty_cache()
    return ms, peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='run')
    args = parser.parse_args()
    import fla
    print(f'label={args.label} fla={fla.__file__} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} '
          f'triton={__import__("triton").__version__} free_gb={torch.cuda.mem_get_info()[0] / 2**30:.1f} '
          'timing=min over 5 reps of the per-call mean (20 calls per rep)', flush=True)
    print('| Workload (B, T, H, D; dtype; mode)  | Triton ms | torch ms | peak MB Triton | peak MB torch |')
    print('| ----------------------------------- | --------- | -------- | -------------- | ------------- |')
    workloads = [(B, T, H, D, dtype, None) for B, T, H, D, dtype in DENSE]
    workloads += [(1, T, H, D, torch.bfloat16, n) for T, n, H, D in VARLEN]
    for B, T, H, D, dtype, n_seq in workloads:
        for mode in ('fwd', 'fwdbwd'):
            (ms_t, peak_t), (ms_o, peak_o) = (measure(B, T, H, D, dtype, n_seq, mode, s) for s in (True, False))
            kind = 'dense' if n_seq is None else f'varlen {n_seq}x{T // n_seq}'
            name = f"`<{B}, {T}, {H}, {D}; {str(dtype).removeprefix('torch.')}; {kind}>` {mode}"
            def fmt(ms, peak):
                return 'OOM' if peak < 0 else (f'{ms:.3f}' if ms < 10 else f'{ms:.2f}')
            def fmt_peak(peak):
                return 'OOM' if peak < 0 else f'{peak:.0f}'
            print(f'| {name:<35} | {fmt(ms_t, peak_t):>9} | {fmt(ms_o, peak_o):>8} | {fmt_peak(peak_t):>14} | {fmt_peak(peak_o):>13} |', flush=True)


if __name__ == '__main__':
    main()
