# -*- coding: utf-8 -*-
"""debug_prof_ce.py — 大批（bs32）下核对交叉熵前向的 mm 事件数与 kernel 时长口径（约 1.5 分钟）。"""
import collections
import sys

import torch
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
X = torch.randint(0, 23000, (32, 384), device=DEV)
Y = torch.randint(0, 23000, (32, 384), device=DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
for _ in range(3):
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    m.zero_grad(set_to_none=True)
torch.cuda.synchronize()
import time
t0 = time.time()
for _ in range(3):
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
torch.cuda.synchronize()
print('forward-only wall (no profiler, 3 runs): %.1f ms' % ((time.time() - t0) / 3 * 1e3))
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    torch.cuda.synchronize()
cpu = [e for e in prof.events() if 'CUDA' not in str(getattr(e, 'device_type', ''))]
dev = [e for e in prof.events() if 'CUDA' in str(getattr(e, 'device_type', ''))]
mm = [e for e in cpu if e.name == 'aten::mm' and (e.kernels or []) and e.input_shapes and list(e.input_shapes[0]) == [256, 768]]
print('aten::mm [256,768] events with kernels: %d' % len(mm))
print('  kernels per event: %s | sum time %.2f ms' % (collections.Counter(len(e.kernels) for e in mm), sum(sum(float(k[-1]) for k in e.kernels) for e in mm) / 1e3))
for e in mm[:4]:
    print('  event ts %d..%d | kernels: %s' % (e.time_range.start, e.time_range.end, [(k[0][:44], round(float(k[-1]), 1)) for k in e.kernels]))
gemm = [e for e in dev if 'cutlass' in e.name and 'bf16' in e.name and (e.self_device_time_total or 0) > 60e3 and (e.self_device_time_total or 0) < 110e3]
print('device events (bf16 cutlass, 60-110 us): %d, sum %.2f ms' % (len(gemm), sum(e.self_device_time_total for e in gemm) / 1e3))
print('device events total: %d | sum self time %.2f ms' % (len(dev), sum((e.self_device_time_total or 0) for e in dev) / 1e3))
print('cpu events: %d | sum kernels[] %.2f ms | sum self_device %.2f ms' % (
    len(cpu), sum(sum(float(k[-1]) for k in (e.kernels or []) if len(k) >= 3) for e in cpu) / 1e3,
    sum((e.self_device_time_total or 0) for e in cpu) / 1e3))
fam = collections.Counter()
cnt = collections.Counter()
for e in dev:
    n = e.name
    key = ('Memcpy' if n.startswith('Memcpy') else 'Memset' if n.startswith('Memset') else 'cuda' if n.startswith('cuda') else
           'splitKreduce' if 'splitKreduce' in n else 'kernel')
    fam[key] += (e.self_device_time_total or 0) / 1e3
    cnt[key] += 1
print('device events by kind: ' + ' | '.join('%s: %d ev, %.2f ms' % (k, cnt[k], fam[k]) for k in fam))
names = collections.Counter((e.name[:60], round((e.self_device_time_total or 0) / 1e3, 1)) for e in dev if (e.self_device_time_total or 0) > 0)
print('most common (name, ms): ' + '; '.join('%s x%d' % (k, v) for k, v in names.most_common(6)))
print('DEBUG PROF CE DONE')
