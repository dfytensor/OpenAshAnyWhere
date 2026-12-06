# -*- coding: utf-8 -*-
"""debug_prof_counts.py — 核对 torch.profiler 的事件口径：kernel 事件是否被重复计入（小批，约 1 分钟）。"""
import collections
import sys

import torch
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
X = torch.randint(0, 23000, (4, 384), device=DEV)
Y = torch.randint(0, 23000, (4, 384), device=DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
opt = torch.optim.AdamW(m.parameters(), lr=3e-4)


def step():
    opt.zero_grad(set_to_none=True)
    with record_function('FWD'):
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
    with record_function('BWD'):
        loss.backward()
    torch.cuda.synchronize()


for _ in range(3):
    step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
    step()
    torch.cuda.synchronize()
evs = prof.events()
dev = [e for e in evs if 'CUDA' in str(getattr(e, 'device_type', ''))]
cpu = [e for e in evs if 'CUDA' not in str(getattr(e, 'device_type', ''))]
print('events: %d | device-type: %d | cpu-type: %d' % (len(evs), len(dev), len(cpu)))
print('device event names (top 8 kinds):', collections.Counter(str(e.name)[:40] for e in dev).most_common(8))
sig = collections.Counter((e.name, e.time_range.start, e.time_range.end) for e in dev)
dups = sum(1 for k, v in sig.items() if v > 1)
print('device events with identical (name, start, end): %d kinds' % dups)
print('sum self_device_time over device events: %.2f ms' % (sum((e.self_device_time_total or 0) for e in dev) / 1e3))
print('sum self_device_time over cpu events: %.2f ms' % (sum((e.self_device_time_total or 0) for e in cpu) / 1e3))
print('sum kernels[] over cpu events: %.2f ms' % (sum(sum(float(k[-1]) for k in (e.kernels or []) if len(k) >= 3) for e in cpu) / 1e3))
top = sorted(dev, key=lambda e: -(e.self_device_time_total or 0))[:10]
for e in top:
    print('   device ev %8.1f us  ts %d..%d  %s' % (e.self_device_time_total or 0, e.time_range.start, e.time_range.end, e.name[:70]))
byk = collections.Counter()
cn = collections.Counter()
for e in dev:
    byk[e.name[:50]] += (e.self_device_time_total or 0) / 1e3
    cn[e.name[:50]] += 1
print('device events by name (top 8 by total ms): ' + ' | '.join('%s: %d ev %.2f ms' % (k, cn[k], v) for k, v in byk.most_common(8)))
# 每个算子挂接的 kernel 时长 vs 同名 kernel 的设备事件时长，抽查 3 个 kernel 名
for kn in ('Memset (Device)', '_decay_bwd_kernel', 'chunk_bwd_kernel_dqkwg'):
    d = [e for e in dev if e.name.startswith(kn)]
    att = [float(k[-1]) for e in cpu for k in (e.kernels or []) if str(k[0]).startswith(kn)]
    print('   %s: device events %d (%.1f us avg) | attached entries %d (%.1f us avg)' % (
        kn, len(d), sum((e.time_range.end - e.time_range.start) for e in d) / max(len(d), 1), len(att), sum(att) / max(len(att), 1)))
# 同一个 kernel 被几个 CPU 算子挂接？
corr = collections.Counter()
for e in cpu:
    for k in (e.kernels or []):
        corr[tuple(k[:2])] += 1
print('kernel entries attached to >1 cpu op: %d of %d' % (sum(1 for v in corr.values() if v > 1), len(corr)))
# 前向里 256x768 @ 768x23004 的 mm：真实发射次数
mm = [e for e in cpu if e.name == 'aten::mm' and e.kernels and e.input_shapes and e.input_shapes[0] == [256, 768]]
print('aten::mm with input [256,768] and kernels: %d | sum kernel time %.2f ms | kernels per event: %s' % (
    len(mm), sum(sum(float(k[-1]) for k in e.kernels) for e in mm) / 1e3, collections.Counter(len(e.kernels) for e in mm)))
if mm:
    e = mm[0]
    print('example kernels:', [(k[0][:50], k[-1]) for k in e.kernels])
ka = prof.key_averages()
r = [x for x in ka if x.key == 'aten::mm' and x.device_time_total > 0]
print('key_averages aten::mm rows: %d' % len(r))
for x in r:
    if x.input_shapes and x.input_shapes[0] == [256, 768]:
        print('   key avg row: count %d, self_device %.2f ms, device_time %.2f ms, device_type %s' % (
            x.count, (x.self_device_time_total or 0) / 1e3, x.device_time_total / 1e3, str(x.device_type)))
print('DEBUG PROF DONE')
