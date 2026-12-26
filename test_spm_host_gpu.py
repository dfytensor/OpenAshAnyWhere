# -*- coding: utf-8 -*-
"""test_spm_host_gpu.py — spm_host 两个后端在 GPU 上的等价性、速度与显存。需要空闲的 GPU（在 DS20 与 DA20 之间跑）。
用法：wsl_venv/bin/python test_spm_host_gpu.py [--quick]
1) 等价性：同一串 (idx, grad)，GpuSparseTable / HostMomentTable / FileBackedTable（/var/tmp 的 ext4 文件）各跑 N 步，比较
   V / m / v / row_step。GPU 上 index_add_ 的原子加顺序不定，所以先量 GpuSparseTable 自己跑两遍的差，作为噪声底。
2) 速度与显存：R = 262,144（n_side 512）与 R = 1,048,576（n_side 1024），每步 98,304 次取行（bs32 × 384 × k8），dv = 512，
   矩 bf16。分别测 gather、反向、step 的耗时（含同步）与表的显存占用。"""
import argparse
import os
import statistics
import sys
import time

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spm import GpuSparseTable          # noqa: E402
from spm_host import FileBackedTable, HostMomentTable   # noqa: E402

DV, N = 512, 32 * 384 * 8
TMP = '/var/tmp/spm_host_gpu_test'


def build(kind, R, path):
    if kind == 'gpu':
        return GpuSparseTable(R, DV, device='cuda', seed=7, state_dtype='bf16')
    if kind == 'host_moments':
        return HostMomentTable(R, DV, device='cuda', seed=7, state_dtype='bf16')
    return FileBackedTable(R, DV, path=path, device='cuda', seed=7, state_dtype='bf16', overwrite=True)


def sync():
    torch.cuda.synchronize()


def run_steps(t, idx, ws, lrs, record=None):
    """gather → (val * w).sum() → backward → step，返回每阶段的毫秒数列表。"""
    tg, tb, ts = [], [], []
    for w, lr in zip(ws, lrs):
        t.zero_grad()
        sync(); t0 = time.perf_counter()
        val = t.gather(idx)
        sync(); t1 = time.perf_counter()
        (val * w).sum().backward()
        sync(); t2 = time.perf_counter()
        t.step(lr)
        sync(); t3 = time.perf_counter()
        tg.append((t1 - t0) * 1e3); tb.append((t2 - t1) * 1e3); ts.append((t3 - t2) * 1e3)
        if record is not None:
            record(t)
    return tg, tb, ts


def reldiff(a, b):
    a, b = a.detach().float().cpu(), b.detach().float().cpu()      # host backends keep their tables in host memory
    return float((a - b).abs().max() / (b.abs().max() + 1e-12))


def equivalence(steps):
    print('=== 1) equivalence on GPU: R = 262,144, %d lookups per step, %d steps ===' % (N, steps))
    R = 262144
    g = torch.Generator(device='cpu').manual_seed(11)
    idx = torch.randint(0, R, (N,), generator=g).cuda()
    ws = [torch.randn(N, DV, generator=g).cuda() for _ in range(steps)]
    lrs = [1e-3 * (0.5 + s % 3) for s in range(steps)]
    path = os.path.join(TMP, 'eq.tbl')
    tables = {'gpu_a': build('gpu', R, None), 'gpu_b': build('gpu', R, None), 'host_moments': build('host_moments', R, None),
              'file': build('file', R, path)}
    for t in tables.values():
        run_steps(t, idx, ws, lrs)
    a, b = tables['gpu_a'], tables['gpu_b']
    print('  noise floor (GpuSparseTable run twice): V %.2e | m %.2e | v %.2e' % (reldiff(a.V, b.V), reldiff(a.m.float(), b.m.float()), reldiff(a.v.float(), b.v.float())))
    for k in ('host_moments', 'file'):
        t = tables[k]
        print('  %-13s vs gpu: V %.2e | m %.2e | v %.2e | row_step equal: %s | V bit-identical to the second gpu run: %s' % (
            k, reldiff(t.V, a.V), reldiff(t.m.float(), a.m.float()), reldiff(t.v.float(), a.v.float()), bool(torch.equal(t.row_step.cpu(), a.row_step.cpu())),
            torch.equal(t.V.detach().cpu(), a.V.detach().cpu())))
        print('  %-13s vs gpu: V %.2e | m %.2e | v %.2e   (same, against the OTHER gpu run: tells noise from bias)' % (
            k, reldiff(t.V, b.V), reldiff(t.m.float(), b.m.float()), reldiff(t.v.float(), b.v.float())))
    del tables
    sync(); torch.cuda.empty_cache()


def speed(R, reps, idx, ws, lrs):
    res = {}
    for kind in ('gpu', 'host_moments', 'file'):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); sync()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        t = build(kind, R, os.path.join(TMP, 'spd_%d.tbl' % R))
        sync()
        build_s = time.perf_counter() - t0
        own = (torch.cuda.memory_allocated() - base) / 2 ** 30
        run_steps(t, idx, ws[:1], lrs[:1])                         # warm-up（含锁页缓冲区的分配）
        torch.cuda.reset_peak_memory_stats(); sync()
        tg, tb, ts = run_steps(t, idx, ws, lrs)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        res[kind] = (statistics.median(tg), statistics.median(tb), statistics.median(ts), own, peak, build_s, t.num_params / 1e9)
        del t
        sync(); torch.cuda.empty_cache()
    print('  table rows %s (%.2f B values per layer) | %d lookups per step | median of %d steps' % (f'{R:,}', res['gpu'][6], N, reps))
    print('  %-13s %9s %9s %9s %9s %11s %9s' % ('backend', 'gather ms', 'bwd ms', 'step ms', 'step tot', 'table GiB', 'build s'))
    for k, v in res.items():
        print('  %-13s %9.1f %9.1f %9.1f %9.1f %11.2f %9.1f   (peak GiB during the step loop %.2f)' % (k, v[0], v[1], v[2], v[0] + v[1] + v[2], v[3], v[5], v[4]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='fewer steps (smoke)')
    a = ap.parse_args()
    assert torch.cuda.is_available(), 'needs the GPU'
    os.makedirs(TMP, exist_ok=True)
    print('GPU: %s | free %.1f GiB / %.1f GiB' % (torch.cuda.get_device_name(0), torch.cuda.mem_get_info()[0] / 2 ** 30,
                                                torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    equivalence(6 if a.quick else 20)
    g = torch.Generator(device='cpu').manual_seed(5)
    reps = 3 if a.quick else 8
    ws = [torch.randn(N, DV, generator=g).cuda() for _ in range(reps)]
    lrs = [1e-3] * reps
    for R in (262144, 1048576):
        print('=== 2) speed: R = %s ===' % f'{R:,}')
        idx = torch.randint(0, R, (N,), generator=g).cuda()
        speed(R, reps, idx, ws, lrs)
    for fn in os.listdir(TMP):
        os.remove(os.path.join(TMP, fn))
    os.rmdir(TMP)
    print('done; scratch removed')


if __name__ == '__main__':
    main()
