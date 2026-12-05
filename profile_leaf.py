# -*- coding: utf-8 -*-
"""profile_leaf.py — 训练步的叶子 kernel 剖析（GPU 空闲时约 3 分钟）
    A. 各阶段 CUDA 时间（torch.cuda.Event，无剖析器，8 次平均）：前向 / 反向 / 裁剪 / 优化器
    B. 前向、C. 反向：只统计叶子 CUDA kernel
      - kernel 数量（精确）与按名称聚合的 GPU 时间（剖析器会把小 kernel 的时长抬高，只看相对多少，绝对值以 A 为准）
      - 按名称聚合的前 N 个 kernel；按 PyTorch 算子聚合的前 N 个（直接指出是哪个算子在发 kernel）
    这是 Triton 融合的选靶依据：融合一段逐元素链，省下的是其中每个中间结果的整趟读写 + 发射开销。
    用 AdamW（前向 / 反向的 kernel 与优化器无关）。OPENASH_CE_BF16_BWD=1 时剖析的是交叉熵的 bf16 反向。

    结构（2026-12-05 修正）：每段剖析都嵌在一个完整训练步里，同一时刻只持有一张计算图——剖析前向时只把前向
    包进 profile，退出后再把这一步的反向 / 裁剪 / 优化器补完；剖析反向同理。旧版本在剖析前向时还挂着另一张
    留给反向剖析的图，第一次前向就报 "CUDA driver error: device not ready"；当时把它记成"剖析器无法追踪 CUDA Graph 进程"
    是误判（本文件修正后同一台机器上剖析成功，见 profile_leaf.out / profile_leaf_ce.out）。最可能的原因是显存：稳态一步的
    峰值分配是 16.35 GB，同时挂两张图会超过 24 GB。
"""
import collections
import sys

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import open_ash_v3 as O
from fastdata import load_stream
from train_ab import build

DEV = 'cuda'
TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 22
ACTS = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
batch = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
AC = torch.autocast('cuda', dtype=torch.bfloat16)
X, Y = batch[:, :-1], batch[:, 1:]
del batch
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
print('CE backward path: %s' % ('bf16 large matmuls (OPENASH_CE_BF16_BWD=1, chunk %d)' % O._CE_BWD_CHUNK if O._CE_BF16_BWD
                                else 'fp32 (default)'))


def classify(k):
    kl = k.lower()
    if kl.startswith('triton'):
        return 'triton codegen (aten)'
    if any(t in kl for t in ('chunk_', 'wy_fast', 'l2norm', 'cumsum', 'solve_tril', 'recompute_w_u', 'fwd_kernel', 'bwd_kernel', 'fused_chunk')):
        return 'fla (triton)'
    if any(t in kl for t in ('_cm_', '_cv_', '_gen_', '_decay_', '_kv_scan', 'triton_', 'kernel')):
        return 'project triton/fused'
    if any(t in kl for t in ('gemm', 'cutlass', 'nvjet', 'syrk', 'sgemm', 'hgemm', 'bmm', 'matmul', 'cublas')):
        return 'matmul'
    if 'elementwise' in kl or 'copy' in kl or 'cat' in kl or 'cat_array' in kl or 'fill' in kl or 'index' in kl or 'triu' in kl or 'pad' in kl or 'slice' in kl or 'where' in kl or 'clamp' in kl or 'gather' in kl or 'flip' in kl or 'unroll' in kl or 'trivial' in kl or 'compare' in kl or 'eq' in kl or 'lt' in kl or 'gt' in kl:
        return 'elementwise/copy/cat'
    if 'reduce' in kl or 'norm' in kl or 'softmax' in kl or 'welford' in kl or 'scan' in kl:
        return 'reduce/norm/scan'
    return 'other'


def _fwd():
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    return loss


def _clip_step():
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()


def step():                                   # 一个完整训练步（恒定的分配序列）
    opt.zero_grad(set_to_none=False)
    loss = _fwd()
    loss.backward()
    _clip_step()
    torch.cuda.synchronize()


def phases(iters=8):                          # 各阶段 CUDA 时间（无剖析器；先预热 3 次）
    ev = {k: [] for k in ('fwd', 'bwd', 'clip', 'opt')}
    for it in range(iters + 3):
        opt.zero_grad(set_to_none=False)
        torch.cuda.synchronize()
        e0, e1, e2, e3, e4 = (torch.cuda.Event(enable_timing=True) for _ in range(5))
        e0.record()
        loss = _fwd()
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


def leaf_report(prof, wall):
    evs = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    by_name = collections.Counter(); cnt = collections.Counter()
    for e in evs:
        by_name[e.name] += e.device_time / 1e3           # µs → ms（torch 2.11：device_time = time_range.elapsed_us()）
        cnt[e.name] += 1
    tot = sum(by_name.values())
    print('  剖析器下墙钟 %.1f ms | GPU kernel %d 次，平均 %.1f µs | kernel 时长合计 %.1f ms' % (wall, len(evs), tot * 1e3 / max(1, len(evs)), tot))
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


print('=== A. 各阶段 CUDA 时间（无剖析器，8 次平均，ms）===')
ph = phases()
print('fwd %.1f | bwd %.1f | clip %.1f | opt %.1f | 合计 %.1f' % (ph['fwd'], ph['bwd'], ph['clip'], ph['opt'], sum(ph.values())))

for _ in range(2):
    step()
with profile(activities=ACTS):                 # CUPTI 先在一步完整的 step 上初始化（不用于统计）
    step()

step()                                         # B. 只剖析前向；这一步的其余部分在剖析器外补完
opt.zero_grad(set_to_none=False)
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
torch.cuda.synchronize()
with profile(activities=ACTS) as prof:
    e0.record()
    loss = _fwd()
    e1.record()
    torch.cuda.synchronize()
f_wall = e0.elapsed_time(e1)
loss.backward()
_clip_step()
torch.cuda.synchronize()
print()
print('=== B. 前向 forward ===')
leaf_ok = True
try:
    leaf_report(prof, f_wall)
except Exception:
    leaf_ok = False
    import traceback
    traceback.print_exc()

step()                                         # C. 只剖析反向
opt.zero_grad(set_to_none=False)
loss = _fwd()
e2, e3 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
torch.cuda.synchronize()
with profile(activities=ACTS) as prof:
    e2.record()
    loss.backward()
    e3.record()
    torch.cuda.synchronize()
b_wall = e2.elapsed_time(e3)
_clip_step()
torch.cuda.synchronize()
print()
print('=== C. 反向 backward ===')
try:
    leaf_report(prof, b_wall)
except Exception:
    leaf_ok = False
    import traceback
    traceback.print_exc()

print()
print('mem: max allocated %.2f GB | reserved %.2f GB | device total %.2f GB' % (
    torch.cuda.max_memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9, torch.cuda.get_device_properties(0).total_memory / 1e9))
print('PROFILE LEAF DONE' if leaf_ok else 'PROFILE LEAF INCOMPLETE (a report raised - see traceback above)')
