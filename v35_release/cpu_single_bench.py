# cpu_single_bench.py — 单线程纯 CPU 基准（约 1 秒）：返回每秒的循环次数（百万），用于判断线程落在 P 核还是 E 核
import time

x = 0
t0 = time.perf_counter()
n = 0
while True:
    for i in range(100000):
        x += i * 3 % 7
    n += 100000
    if time.perf_counter() - t0 > 1.0:
        break
print('%.2f Mloop/s' % (n / 1e6 / (time.perf_counter() - t0)))
