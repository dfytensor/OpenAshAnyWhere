# -*- coding: utf-8 -*-
"""profile_step.py — v53dmp 训练步剖析（GPU 空闲时约 2 分钟）
   A. 一个完整训练步（前向 / 反向 / 裁剪 / 优化器）各阶段的 CUDA 时间；AdamW 与 DMuon 两种优化器
   B. 逐 kernel：按 CUDA 累计时间排序的前 N 个（名称 / 次数 / 总毫秒 / 占比）——Triton 融合的候选
   C. DMuon 的 Newton–Schulz：单个矩阵的耗时随形状的变化（判断是发射受限还是算力受限）
      以及 DMuon 自带的 CUDA Graph 开关（DMUON_NS_CUDA_GRAPH=1）能否直接用于 ns.local
输出写 profile_step.out。
"""
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dmuon_single import DMuonSingle, default_muon_predicate
from fastdata import load_stream
from train_ab import build

DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt').cuda()
batch = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
AC = torch.autocast('cuda', dtype=torch.bfloat16)
X, Y = batch[:, :-1], batch[:, 1:]
del batch


def phases(opt, iters=8):
    """各阶段 CUDA 时间（用 torch.cuda.Event 计时；先预热）"""
    ev = {k: [] for k in ('fwd', 'bwd', 'clip', 'opt')}
    for it in range(iters + 3):
        opt.zero_grad(set_to_none=False)
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True); e3 = torch.cuda.Event(enable_timing=True)
        e4 = torch.cuda.Event(enable_timing=True)
        e0.record()
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        e1.record()
        loss.backward()
        e2.record()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        e3.record()
        opt.step()
        e4.record()
        torch.cuda.synchronize()
        if it >= 3:
            ev['fwd'].append(e0.elapsed_time(e1)); ev['bwd'].append(e1.elapsed_time(e2))
            ev['clip'].append(e2.elapsed_time(e3)); ev['opt'].append(e3.elapsed_time(e4))
    return {k: sum(v) / len(v) for k, v in ev.items()}


opt_adamw = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
opt_dmuon = DMuonSingle(named, use_muon=default_muon_predicate, lr=0.02, momentum=0.95, weight_decay=0.0, adamw_lr=3e-4)
muon_params = opt_dmuon.param_groups[0]['params']

print('=== A. 各阶段 CUDA 时间（ms，8 次平均）===')
for name, opt in (('AdamW', opt_adamw), ('DMuon', opt_dmuon)):
    ph = phases(opt)
    print('%-6s fwd %.1f | bwd %.1f | clip %.1f | opt %.1f | 合计 %.1f' % (name, ph['fwd'], ph['bwd'], ph['clip'], ph['opt'], sum(ph.values())))

# ---- 只量 Muon 部分：对真实梯度直接调 _muon_update（lr=0：照常算 NS，但不改权重）----
opt_dmuon.zero_grad(set_to_none=False)
with AC:
    loss, _ = m.forward_loss(X, Y, fused_ce=True)
loss.backward()
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():          # step() 本身带 no_grad；这里直接调内部函数，需要显式包一层
    for _ in range(10):
        for p in muon_params:
            if p.grad is not None:
                DMuonSingle._muon_update(p, p.grad, opt_dmuon.state[p], opt_dmuon._ns, 5, 0.95, True, 0.0, 0.0)
torch.cuda.synchronize()
print('Muon-only step (lr=0, 10 次平均): %.1f ms for %d params' % ((time.time() - t0) / 10 * 1e3, len(muon_params)))

print()
print('=== B. 逐 kernel（DMuon 完整训练步，前 30 个，按 CUDA 累计时间）===')
opt_dmuon.zero_grad(set_to_none=False)
with AC:
    loss, _ = m.forward_loss(X, Y, fused_ce=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
opt_dmuon.step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    opt_dmuon.zero_grad(set_to_none=False)
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt_dmuon.step()
    torch.cuda.synchronize()
ka = prof.key_averages()
rows = [r for r in ka if r.device_time_total > 0 and not r.key.startswith(('cuda', 'ProfilerStep', 'cudaLaunch', 'cudaDevice'))]
tot = sum(r.device_time_total for r in rows)
print('kernels with GPU time: %d kinds | total CUDA time %.1f ms' % (len(rows), tot / 1e3))
print('%-7s %-6s %9s %6s  %s' % ('ms', 'calls', 'ms/call', '%', 'kernel'))
for r in sorted(rows, key=lambda r: -r.device_time_total)[:30]:
    print('%7.2f %-6d %9.4f %5.1f%%  %s' % (r.device_time_total / 1e3, r.count, r.device_time_total / 1e3 / r.count,
                                          r.device_time_total / tot * 100, r.key[:95]))
import collections
cls = collections.Counter()
for r in rows:
    k = r.key
    if 'gemm' in k or 'cutlass' in k or 'sgemm' in k or 'hgemm' in k or 'nvjet' in k or 'cublas' in k or 'matmul' in k.lower() or 'tgv' in k.lower() or 'bmm' in k.lower():
        c = 'matmul'
    elif 'triton' in k.lower() or '_kernel' in k.lower() and 'elementwise' not in k.lower():
        c = 'triton/fused'
    elif 'fla' in k.lower() or 'chunk' in k.lower() or 'delta' in k.lower() or 'wy' in k.lower() or 'l2norm' in k.lower() or 'cumsum' in k.lower() or 'chunk_' in k.lower():
        c = 'fla'
    else:
        c = 'elementwise/copy/other'
    cls[c] += r.device_time_total
print('--- by class ---')
for c, v in cls.most_common():
    print('  %-28s %7.2f ms  %5.1f%%' % (c, v / 1e3, v / tot * 100))

print()
print('=== C. Newton–Schulz 单次耗时随形状（DMuon ns.local，5 步）===')
from dmuon.optim.newton_schulz import NewtonSchulz
ns = opt_dmuon._ns
for shape in ((2304, 768), (1920, 768), (1408, 768), (896, 768), (768, 384), (384, 768), (256, 128), (128, 128)):
    G = torch.randn(*shape, device=DEV)
    for _ in range(3):
        O = ns.local(G, 5)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20):
        O = ns.local(G, 5)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 20 * 1e3
    # 同形状下 CUDA Graph 捕获整个 NS 调用后回放的耗时
    gdt = float('nan')
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                O = ns.local(G, 5)
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            Og = ns.local(G, 5)
        gr.replay(); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20):
            gr.replay()
        torch.cuda.synchronize()
        gdt = (time.time() - t0) / 20 * 1e3
        same = (Og - O).abs().max().item()
    except Exception as e:
        same = repr(e)[:80]
    print('  %-10s eager %.3f ms | CUDA-graph replay %.3f ms | graph output vs eager max|Δ|: %s' % (str(shape), dt, gdt, same))
print('PROFILE STEP DONE')
