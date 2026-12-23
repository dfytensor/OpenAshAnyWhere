# -*- coding: utf-8 -*-
"""bench_nvme_4k.py (temp) - random-read capability of the WSL ext4 disk (a VHDX on the F: NVMe) with O_DIRECT, i.e. cold reads that
bypass the page cache. This is what a file-backed value table costs per touched row (one 4 KB page per row) when the table does not
fit in RAM. Usage (WSL): python bench_nvme_4k.py"""
import mmap
import os
import statistics
import sys
import threading
import time

sys.stdout.reconfigure(encoding='utf-8')
P = '/var/tmp/bench_4k.bin'
SIZE = 4 << 30
if not os.path.exists(P) or os.path.getsize(P) != SIZE:
    blk = os.urandom(1 << 26) if False else bytes(range(256)) * 262144          # 64 MB block
    with open(P, 'wb') as f:
        for _ in range(SIZE >> 26):
            f.write(blk)
        f.flush()
        os.fsync(f.fileno())
fd = os.open(P, os.O_RDONLY | os.O_DIRECT)


def worker(n, row, out):
    mm = mmap.mmap(-1, row)
    view = memoryview(mm)[:row]
    lat = []
    rng = threading.get_native_id() * 2654435761
    for _ in range(n):
        rng = (rng * 6364136223846793005 + 1442695040888963407) & ((1 << 61) - 1)
        off = (rng % (SIZE // row)) * row
        t0 = time.perf_counter()
        os.preadv(fd, [view], off)
        lat.append(time.perf_counter() - t0)
    out.append(lat)
    view.release()
    mm.close()


print('file %s (%.1f GB), O_DIRECT, ext4 on the WSL VHDX' % (P, SIZE / 2 ** 30))
print('%-22s %8s %10s %9s %9s %9s' % ('setting', 'reads', 'IOPS', 'mean ms', 'p50 ms', 'p99 ms'))
for row, threads, total in ((4096, 1, 20000), (4096, 8, 100000), (4096, 32, 200000), (4096, 128, 300000), (16384, 32, 200000)):
    per = total // threads
    out = []
    ts = [threading.Thread(target=worker, args=(per, row, out)) for _ in range(threads)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    el = time.perf_counter() - t0
    lat = sorted(x for l_ in out for x in l_)
    print('%-22s %8d %10.0f %9.3f %9.3f %9.3f        (%.2f GB/s)' % (
        '%d KB x %d thr' % (row // 1024, threads), len(lat), len(lat) / el, statistics.mean(lat) * 1e3,
        lat[len(lat) // 2] * 1e3, lat[int(len(lat) * 0.99)] * 1e3, len(lat) * row / el / 1e9), flush=True)
os.close(fd)
os.remove(P)
print('benchmark file removed')
