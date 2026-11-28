# -*- coding: utf-8 -*-
"""speed_bench.py — 训练步速提速实验（GPU 空闲时运行；显存占用 > 8GB 或有 train_ab 在跑则拒绝运行）

每种方式都与 eager 做严格的数值一致性检验：同初始权重、同批次序列、含锚定项（与真实循环逐项相同），
比对前 N_CHECK 步 loss 轨迹 + 第 N_CHECK 步后同一个参数张量。

模式：
  eager           现状：autocast bf16 + 逐步 Python 发射（含同代码两次运行的噪声底）
  scaling         eager 在 bs ∈ {1,2,4,8,16} 下的步时：bs1 越接近 bs16，越说明是发射开销主导
  profile         torch.profiler 剖析 eager：GPU 上 kernel 自耗时合计 / 步（GPU 忙碌占比）、每步 kernel 数
  compile         torch.compile(包住 forward_loss 的函数)   —— 注意 forward_loss 走 _hidden 而非 forward，
                  torch.compile(model) 不会被训练路径用到
  reduce-overhead torch.compile(..., mode='reduce-overhead')
  cuda-graph      手工捕获"前向+反向+锚定+裁剪+优化器"整步（AdamW capturable，lr 为 CUDA 张量）

CUDA Graph 的严格检验做法：预热时 lr=0（权重不变）→ 预热后把优化器状态清零 → 恢复 lr → 捕获；
回放的起点与"从头开始的 eager（同为 capturable AdamW）"完全相同，loss 轨迹可直接逐位比。

用法：python speed_bench.py [mode ...]      （默认全部）
"""
import gc
import os
import subprocess
import sys
import time
import traceback

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def gpu_guard():
    """不创建 CUDA 上下文（创建本身要占数百 MB），只用 pgrep 与 nvidia-smi 判断"""
    r = subprocess.run(['pgrep', '-f', 'train_ab.py'], capture_output=True, text=True)
    if r.returncode == 0:
        print('REFUSING TO RUN: a train_ab.py process is alive. Run only when no training is running.')
        sys.exit(3)
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().split('\n')[0].split(',')
    used, total = int(out[0]), int(out[1])
    if used > 8000:
        print('REFUSING TO RUN: %d MiB already in use on the GPU (training active?). Run only when the GPU is idle.'
              % used)
        sys.exit(3)
    print('GPU before start: %d MiB used of %d MiB' % (used, total), flush=True)


gpu_guard()

from train_ab import build
from fastdata import load_stream

DEV = 'cuda'
L = 384
N_WARM, N_TIME, N_CHECK, N_PROF = 10, 40, 5, 10
N_ALL = N_WARM + N_TIME + N_CHECK + N_PROF
LR = 3e-4
ANCHOR = 3e-6               # 与 dn@80k / dms@80k 的 --anchor_lambda 相同
DATA = '/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt'
BS_LIST = (1, 2, 4, 8, 16)
modes = sys.argv[1:] or ['eager', 'scaling', 'profile', 'compile', 'reduce-overhead', 'cuda-graph']

torch.manual_seed(2024)
stream = load_stream(DATA).cuda()
val = stream[-200_000:]
g = torch.Generator().manual_seed(7)
B = {}
for bs in BS_LIST:
    out = []
    for _ in range(N_ALL):
        idx = torch.randint(0, val.shape[0] - L - 1, (bs,), generator=g).cuda()
        out.append((val[idx].contiguous(), val[idx + 1].contiguous()))
    B[bs] = out
del stream, val
gc.collect()
torch.cuda.empty_cache()

torch.manual_seed(2024)
_master = build('v53dms')
MASTER = {k: v.clone() for k, v in _master.state_dict().items()}
del _master


def find_probe(keys):
    for k in keys:
        if k.endswith('self_attention_linear.combined.weight') or k.endswith('self_attention_linear.combined'):
            return k
    return next(k for k in keys if MASTER[k].dim() >= 2 and MASTER[k].numel() > 10000)


PROBE_KEY = find_probe(list(MASTER))
print('probe tensor: %s' % PROBE_KEY, flush=True)


def getp(m):
    return m.state_dict()[PROBE_KEY]


def fresh(capturable=False):
    torch.manual_seed(2024)
    m = build('v53dms')
    m.load_state_dict(MASTER)
    m.train().cuda()
    lr = torch.tensor(LR, device=DEV) if capturable else LR
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01,
                            capturable=capturable)
    anc = [(p, p.detach().clone()) for n, p in m.named_parameters()
           if n.endswith('kv_beta_w') or n.endswith('o_mix')]
    return m, opt, anc


def anchor_loss(anc):
    s = torch.zeros((), device=DEV)
    for p, p0 in anc:
        s = s + (p.float() - p0.float()).pow(2).sum()
    return ANCHOR * s


def step_body(m, opt, anc, x, y, fl=None):
    """与 train_ab 的训练步逐项相同：zero_grad → forward → 锚定 → backward → 裁剪 → step"""
    opt.zero_grad()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, _ = (fl or m.forward_loss)(x, y, fused_ce=True)
    loss = loss + anchor_loss(anc)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    return loss


def cpu_seconds():
    with open('/proc/self/stat') as f:
        p = f.read()
    f = p[p.rindex(')') + 2:].split()
    return (int(f[11]) + int(f[12])) / os.sysconf('SC_CLK_TCK')


eager_ms = {}


def timed(fn, first, label, bs):
    torch.cuda.synchronize()
    c0, t0 = cpu_seconds(), time.time()
    for i in range(first, first + N_TIME):
        fn(i)
    torch.cuda.synchronize()
    dt, dc = time.time() - t0, cpu_seconds() - c0
    ms = dt / N_TIME * 1e3
    print('%-18s %6.1f ms/step | %5.2f 万 tok/s | CPU %3.0f%% of one core' % (
        label, ms, bs * L * N_TIME / dt / 1e4, dc / dt * 100), flush=True)
    return ms


def reference(capturable=False):
    m, o, anc = fresh(capturable)
    ref = [step_body(m, o, anc, *B[16][i]).item() for i in range(N_CHECK)]
    ref_p = getp(m).clone()
    del m, o, anc
    gc.collect()
    torch.cuda.empty_cache()
    return ref, ref_p


def report_diff(name, ref, ref_p, got, m, extra=''):
    dl = max(abs(a - b) for a, b in zip(ref, got))
    dp = (ref_p - getp(m)).abs().max().item()
    print('   %-14s loss 最大差 %.2e | 第 %d 步后 %s 最大差 %.2e（尺度 %.3f）%s' % (
        name, dl, N_CHECK, PROBE_KEY.split('.')[-2], dp, ref_p.abs().max().item(), extra), flush=True)


for mode in modes:
    print('=== %s ===' % mode, flush=True)
    t0 = time.time()
    if mode == 'eager':
        ref, ref_p = reference()
        print('   参照 loss（前 %d 步）: %s' % (N_CHECK, ' '.join('%.5f' % v for v in ref)), flush=True)
        m, o, anc = fresh()
        again = [step_body(m, o, anc, *B[16][i]).item() for i in range(N_CHECK)]
        report_diff('eager 重跑', ref, ref_p, again, m, '  ← 噪声底（同代码两次运行）')

        def eager(i):
            step_body(m, o, anc, *B[16][i])
        for i in range(N_CHECK, N_CHECK + N_WARM):
            eager(i)
        eager_ms[16] = timed(eager, N_CHECK + N_WARM, 'eager bs16', 16)
        del m, o, anc

    elif mode == 'scaling':
        for bs in BS_LIST:
            m, o, anc = fresh()

            def sc(i, m=m, o=o, anc=anc, bs=bs):
                step_body(m, o, anc, *B[bs][i])
            for i in range(N_WARM):
                sc(i)
            eager_ms[bs] = timed(sc, N_WARM, 'eager bs%d' % bs, bs)
            del m, o, anc
            gc.collect()
            torch.cuda.empty_cache()
        print('   bs1 的步时是 bs16 的 %.0f%%（越接近 100%，越说明是 CPU 发射开销主导）' % (
            eager_ms[1] / eager_ms[16] * 100), flush=True)

    elif mode == 'profile':
        from torch.profiler import ProfilerActivity, profile
        m, o, anc = fresh()

        def pr(i):
            step_body(m, o, anc, *B[16][i])
        for i in range(N_CHECK + N_WARM):
            pr(i)
        eager_ms[16] = timed(pr, N_CHECK + N_WARM, 'eager bs16', 16)
        first = N_CHECK + N_WARM + N_TIME
        acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        try:
            with profile(activities=acts) as prof:
                for i in range(first, first + N_PROF):
                    pr(i)
                torch.cuda.synchronize()
        except Exception as e:
            print('   CUDA 活动剖析不可用（%s），退回仅 CPU' % repr(e)[:160], flush=True)
            acts = [ProfilerActivity.CPU]
            with profile(activities=acts) as prof:
                for i in range(first, first + N_PROF):
                    pr(i)
                torch.cuda.synchronize()
        ka = prof.key_averages()

        def dev_us(e):
            return getattr(e, 'self_device_time_total', 0) or getattr(e, 'self_cuda_time_total', 0)

        cpu_ms = sum(e.self_cpu_time_total for e in ka) / N_PROF / 1e3
        if ProfilerActivity.CUDA in acts:
            gpu_ms = sum(dev_us(e) for e in ka) / N_PROF / 1e3
            try:
                nk = sum(1 for ev in prof.events() if 'CUDA' in str(ev.device_type)) / N_PROF
            except Exception:
                nk = float('nan')
            print('   剖析 %d 步（bs16）：GPU 上 kernel 自耗时合计 %.1f ms/步 | CPU 侧合计 %.1f ms/步（含剖析开销）| kernel 约 %.0f 个/步'
                  % (N_PROF, gpu_ms, cpu_ms, nk), flush=True)
            if 16 in eager_ms:
                print('   → GPU 忙碌占比 ≈ %.0f%%（%.1f / %.1f ms；其余时间是 GPU 在等 CPU 发射）'
                      % (gpu_ms / eager_ms[16] * 100, gpu_ms, eager_ms[16]), flush=True)
        else:
            print('   剖析 %d 步（bs16，仅 CPU）：CPU 侧合计 %.1f ms/步（含剖析开销）' % (N_PROF, cpu_ms), flush=True)
        key = 'self_device_time_total' if hasattr(ka[0], 'self_device_time_total') else 'self_cuda_time_total'
        if ProfilerActivity.CUDA in acts:
            print(ka.table(sort_by=key, row_limit=25))
        print(ka.table(sort_by='self_cpu_time_total', row_limit=30), flush=True)
        del m, o, anc

    elif mode in ('compile', 'reduce-overhead'):
        ref, ref_p = reference()
        m, o, anc = fresh()
        cfl = None
        try:
            cfl = torch.compile(lambda a, b: m.forward_loss(a, b, fused_ce=True),
                                mode='reduce-overhead' if mode == 'reduce-overhead' else None)

            def cs(i):
                return step_body(m, o, anc, *B[16][i], fl=cfl)
            tc = time.time()
            got = [cs(i).item() for i in range(N_CHECK)]
            n_graphs = None
            try:
                from torch._dynamo.utils import counters
                n_graphs = dict(counters['stats']).get('unique_graphs')
            except Exception:
                pass
            report_diff(mode, ref, ref_p, got, m, '  | 编译+前 %d 步 %.0fs | 唯一图数量 %s' % (
                N_CHECK, time.time() - tc, n_graphs))
            for i in range(N_CHECK, N_CHECK + N_WARM):
                cs(i)
            timed(cs, N_CHECK + N_WARM, mode, 16)
        except Exception:
            traceback.print_exc()
            print('   %s FAILED (see traceback above)' % mode, flush=True)
        del m, o, anc
        del cfl
        gc.collect()
        torch.cuda.empty_cache()

    elif mode == 'cuda-graph':
        ref, ref_p = reference(capturable=True)
        m = o = anc = None
        try:
            m, o, anc = fresh(capturable=True)
            lr_t = o.param_groups[0]['lr']
            assert isinstance(lr_t, torch.Tensor), 'capturable AdamW should hold the lr tensor'
            x_s = torch.zeros(16, L, dtype=torch.long, device=DEV)
            y_s = torch.zeros(16, L, dtype=torch.long, device=DEV)
            lr_t.zero_()                                   # 预热 lr=0：权重不变
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for i in range(8):
                    x_s.copy_(B[16][i][0])
                    y_s.copy_(B[16][i][1])
                    step_body(m, o, anc, x_s, y_s)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            dw = (getp(m) - MASTER[PROBE_KEY].cuda()).abs().max().item()
            for st in o.state.values():                    # 优化器状态清零 → 回放起点 = 全新优化器
                if 'step' in st:
                    st['step'].zero_()
                st['exp_avg'].zero_()
                st['exp_avg_sq'].zero_()
            lr_t.fill_(LR)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                loss_s = step_body(m, o, anc, x_s, y_s)
            torch.cuda.synchronize()

            def rp(i):
                x_s.copy_(B[16][i][0])
                y_s.copy_(B[16][i][1])
                graph.replay()
            got = []
            for i in range(N_CHECK):
                rp(i)
                torch.cuda.synchronize()
                got.append(loss_s.item())
            report_diff(mode, ref, ref_p, got, m, '  | 预热期间权重漂移 %.1e' % dw)
            for i in range(N_CHECK, N_CHECK + N_WARM):
                rp(i)
            timed(rp, N_CHECK + N_WARM, mode, 16)
        except Exception:
            traceback.print_exc()
            print('   cuda-graph FAILED (see traceback above)', flush=True)
        del m, o, anc
        gc.collect()
        torch.cuda.empty_cache()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print('   (%s 总用时 %.0fs)' % (mode, time.time() - t0), flush=True)

print('eager ms/step by bs:', {k: round(v, 1) for k, v in eager_ms.items()}, flush=True)
print('SPEED BENCH DONE', flush=True)
