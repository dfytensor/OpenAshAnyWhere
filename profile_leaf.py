# -*- coding: utf-8 -*-
"""profile_leaf.py — 训练步的叶子 kernel 剖析（GPU 空闲时约 3 分钟）
   把一步拆成 前向 / 反向 / 优化器 三段分别剖析，每段只统计叶子 CUDA kernel：
     - GPU 忙碌时间 / 墙钟时间（忙碌率低 = 发射受限；接近 100% = 只能靠减少访存来提速）
     - kernel 数量与平均时长
     - 按名称聚合的前 N 个 kernel；按 PyTorch 算子聚合的 self CUDA 时间前 N 个（直接指出是哪个算子在发 kernel）
   这是 Triton 融合的选靶依据：融合一段逐元素链，省下的是其中每个中间结果的整趟读写。
"""
import collections
import sys

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dmuon_single import DMuonSingle, default_muon_predicate
from fastdata import load_stream
from train_ab import build

DEV = 'cuda'
TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 22
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
batch = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
AC = torch.autocast('cuda', dtype=torch.bfloat16)
X, Y = batch[:, :-1], batch[:, 1:]
del batch
opt = DMuonSingle(named, use_muon=default_muon_predicate, lr=0.02, momentum=0.95, weight_decay=0.0, adamw_lr=3e-4)


def classify(k):
    kl = k.lower()
    if kl.startswith('triton'):
        return 'triton codegen (aten)'
    if any(t in kl for t in ('chunk_', 'wy_fast', 'l2norm', 'cumsum', 'solve_tril', 'recompute_w_u', 'fwd_kernel', 'bwd_kernel', 'fused_chunk', 'chunk_')):
        return 'fla (triton)'
    if any(t in kl for t in ('_cm_', '_cv_', '_gen_', '_decay_', '_kv_scan', 'triton_', 'kernel')):
        return 'project triton/fused'
    if any(t in kl for t in ('gemm', 'cutlass', 'nvjet', 'syrk', 'sgemm', 'hgemm', 'bmm', 'matmul', 'cublas')):
        return 'matmul'
    if 'elementwise' in kl or 'copy' in kl or 'cat' in kl or 'fill' in kl or 'index' in kl or 'triu' in kl or 'pad' in kl or 'slice' in kl or 'where' in kl or 'clamp' in kl or 'gather' in kl or 'flip' in kl or 'unroll' in kl:
        return 'elementwise/copy/cat'
    if 'reduce' in kl or 'norm' in kl or 'softmax' in kl or 'welford' in kl or 'scan' in kl:
        return 'reduce/norm/scan'
    return 'other'


def run_phase(label, fn):
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
    wall = e0.elapsed_time(e1)
    evs = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    by_name = collections.Counter(); cnt = collections.Counter()
    for e in evs:
        by_name[e.name] += e.duration / 1e3        # µs → ms
        cnt[e.name] += 1
    tot = sum(by_name.values())
    print()
    print('=== %s：墙钟 %.1f ms | GPU 忙碌 %.1f ms（%.0f%%）| kernel %d 次，平均 %.1f µs ===' % (
        label, wall, tot, tot / wall * 100, len(evs), tot * 1e3 / max(1, len(evs))))
    cls = collections.Counter(); cls_n = collections.Counter()
    for k, v in by_name.items():
        c = classify(k); cls[c] += v; cls_n[c] += cnt[k]
    for c, v in cls.most_common():
        print('  %-26s %7.1f ms  %5.1f%%  (%d kernels)' % (c, v, v / tot * 100, cls_n[c]))
    print('  --- top kernels ---')
    for k, v in by_name.most_common(TOP):
        print('  %7.2f ms %5d x %7.1f µs  %s' % (v, cnt[k], v / cnt[k] * 1e3, k[:104]))
    ops = sorted([r for r in prof.key_averages() if r.key.startswith('aten::') and r.self_device_time_total > 0],
                 key=lambda r: -r.self_device_time_total)
    print('  --- top aten ops by self CUDA time（发这些 kernel 的算子）---')
    for r in ops[:TOP]:
        print('  %7.2f ms self  %5d calls  %s' % (r.self_device_time_total / 1e3, r.count, r.key[:60]))
    return wall, tot


def _fwd():
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    return loss


for _ in range(4):                                   # 预热（含 NS graph 捕获）
    loss = _fwd()
    opt.zero_grad(set_to_none=False)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
torch.cuda.synchronize()

loss = _fwd()                                        # 这次前向的图留给下面剖析反向用
opt.zero_grad(set_to_none=False)
f_wall, f_gpu = run_phase('前向 forward', _fwd)
b_wall, b_gpu = run_phase('反向 backward', lambda: loss.backward())
torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
o_wall, o_gpu = run_phase('优化器 step（DMuon，NS graph）', opt.step)
print()
print('mem: max allocated %.2f GB | reserved %.2f GB | device total %.2f GB' % (
    torch.cuda.max_memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9, torch.cuda.get_device_properties(0).total_memory / 1e9))
print('PROFILE LEAF DONE')
