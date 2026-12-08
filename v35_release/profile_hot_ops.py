# -*- coding: utf-8 -*-
"""profile_hot_ops.py — 压耗时用的热点表：现行最快的配置（四个加速开关全开）下，一步训练里每个算子 × 形状占多少 GPU 时间，
   前向 / 反向 / 裁剪与优化器分开。只读诊断，约 2 分钟。输出写 profile_hot_ops.out。
   做法：torch.profiler（record_shapes），每个 profile 上下文只放一步（剖析器每个周期结束会清事件，多步放一起口径会乱），
        共剖析两步后相加除二；只对挂在 CPU 算子上的 kernel 时长求和（嵌套算子不重复计数）；
        阶段划分：FWD / BWD / OPT 三个标注的时间范围 + 线程——主线程上落在 FWD 范围内的算子是前向，落在 OPT 范围内的是
        裁剪与优化器，其余线程（autograd 线程）的是反向。可选（DEBUG_STACK=1）打印堆栈帧的格式，用来找源码行。
"""
import collections
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM, 'run with all four speedups on'
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
ARCH = os.environ.get('HOT_ARCH', 'v53dmk')          # 默认 = 此前的行为；LEAN 之后用 HOT_ARCH=v53dy HOT_FUSED=1 看精简版
torch.manual_seed(2024)
m = build(ARCH).to(DEV)
m.train()
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
win = torch.stack([stream[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
X, Y = win[:, :-1].contiguous(), win[:, 1:].contiguous()
del win
AC = torch.autocast('cuda', dtype=torch.bfloat16)
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01,
                        fused=os.environ.get('HOT_FUSED', '0') == '1')


def step():
    opt.zero_grad(set_to_none=True)
    with record_function('FWD'):
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
    with record_function('BWD'):
        loss.backward()
    with record_function('OPT'):
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


for _ in range(4):
    step()
torch.cuda.synchronize()
STACK = os.environ.get('DEBUG_STACK', '0') == '1'
WITH_STACK = os.environ.get('WITH_STACK', '0') == '1'
per = collections.OrderedDict()
tot_phase = collections.Counter()
k_direct = [0.0, 0]
stack_sampled = False


def tid_of(ev):
    return getattr(ev, 'tid', None) if getattr(ev, 'tid', None) is not None else getattr(ev, 'thread', None)


def py_line(ev):
    st = getattr(ev, 'stack', None) or []
    best = None
    for fr in st:
        fn = getattr(fr, 'filename', None)
        ln = getattr(fr, 'lineno', None)
        if fn is None and isinstance(fr, (list, tuple)) and len(fr) >= 3:
            fn, ln = fr[1], fr[2]
        if fn and '/OpenASH2605/' in str(fn) and 'site-packages' not in str(fn) and 'profile_hot_ops' not in str(fn):
            best = '%s:%s' % (str(fn).rsplit('/', 1)[-1], ln)
    return best or ''


def sig(shapes):
    out = []
    for s in shapes:
        out.append('x'.join(str(d) for d in s) or '()' if isinstance(s, (list, tuple)) else 's')
    return ','.join(out)[:70]


def fam_of(kn):
    k = kn.lower()
    if 'copy' in k:
        return 'cast/copy'
    if 'add' in k and 'gemm' not in k:
        return 'add'
    if 'binary' in k:
        return 'mul/binary'
    if 'gemm' in k or 'cutlass' in k or 'nvjet' in k or 'splitkreduce' in k:
        return 'gemm'
    if 'reduce' in k or 'norm' in k or 'softmax' in k:
        return 'reduce/norm'
    if kn.startswith('_'):
        return 'triton-ours'
    if kn.startswith(('chunk_', 'l2norm', 'recompute', 'prepare_')):
        return 'fla'
    if kn.startswith('Memset') or kn.startswith('Memcpy'):
        return 'memset/memcpy'
    return 'other'


for it in range(2):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=WITH_STACK) as prof:
        step()
        torch.cuda.synchronize()
    evs = prof.events()
    ann = {e.name: (e.time_range.start, e.time_range.end, tid_of(e)) for e in evs if e.name in ('FWD', 'BWD', 'OPT')}
    for e in evs:
        # 标注（FWD / BWD / OPT）在设备侧也有一条事件，时长是首末 kernel 之间的跨度（含空隙），不是 kernel 时间，剔除
        if e.name in ('FWD', 'BWD', 'OPT'):
            continue
        if 'CUDA' in str(getattr(e, 'device_type', '')) and (e.self_device_time_total or 0) > 0:
            k_direct[0] += e.self_device_time_total
            k_direct[1] += 1
    for ev in evs:
        name = ev.name
        if name in ('FWD', 'BWD', 'OPT'):
            continue
        ks = getattr(ev, 'kernels', None) or []
        if not ks:
            continue
        us = sum(float(k[-1]) for k in ks if len(k) >= 3)
        if us <= 0:
            continue
        if STACK and not stack_sampled and us > 30:
            st = getattr(ev, 'stack', None)
            print('STACK SAMPLE for %s: type %s | len %s | first 3: %s' % (name, type(st).__name__, len(st or []), [repr(x)[:160] for x in (st or [])[:3]]))
            stack_sampled = True
        t0, tid = ev.time_range.start, tid_of(ev)
        if 'FWD' in ann and tid == ann['FWD'][2] and ann['FWD'][0] <= t0 <= ann['FWD'][1]:
            phase = 'fwd'
        elif 'OPT' in ann and tid == ann['OPT'][2] and ann['OPT'][0] <= t0 <= ann['OPT'][1]:
            phase = 'opt'
        else:
            phase = 'bwd'
        kn = str(ks[0][0])
        key = (phase, name, sig(ev.input_shapes or []), kn[:46], py_line(ev) if WITH_STACK else '')
        a = per.setdefault(key, [0.0, 0])
        a[0] += us / 1e3 / 2
        a[1] += 0.5
        tot_phase[phase] += us / 1e3 / 2

NROWS = int(os.environ.get('HOT_ROWS', '45'))
print('torch %s | %s | 一步 = 前向 + 反向 + 裁剪 + AdamW（%s），bs32×384，六个加速开关全开；两步各自单独剖析后取平均' % (
    torch.__version__, ARCH, '融合' if os.environ.get('HOT_FUSED', '0') == '1' else '普通'))
print('kernel 直接求和：%.1f ms/步，%.0f 次/步 | 经算子挂接的合计：fwd %.1f | bwd %.1f | opt %.1f | 共 %.1f ms/步' % (
    k_direct[0] / 1e3 / 2, k_direct[1] / 2, tot_phase['fwd'], tot_phase['bwd'], tot_phase['opt'], sum(tot_phase.values())))
for phase in ('fwd', 'bwd', 'opt'):
    rows = sorted(((v[0], v[1], k) for k, v in per.items() if k[0] == phase), reverse=True)
    fam = collections.Counter()
    for ms, c, k in rows:
        fam[fam_of(k[3])] += ms
    print()
    print('=== %s：kernel 合计 %.1f ms | 按类型：%s ===' % (
        phase, tot_phase[phase], ' | '.join('%s %.1f' % (f, v) for f, v in fam.most_common())))
    print('  %7s %5s %7s  %-28s %-40s %-34s %s' % ('ms/步', '次数', 'µs/次', '算子', '形状', 'kernel', '源码行' if WITH_STACK else ''))
    for ms, c, k in rows[:NROWS]:
        print('  %7.2f %5.0f %7.0f  %-28s %-40s %-34s %s' % (ms, c, ms * 1e3 / max(c, 0.5), k[1][:28], k[2][:40], k[3][:34], k[4]))
    print('  …… 其余 %d 种合计 %.1f ms' % (max(len(rows) - NROWS, 0), sum(r[0] for r in rows[NROWS:])))
print('PROFILE HOT OPS DONE')
