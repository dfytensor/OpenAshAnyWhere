# -*- coding: utf-8 -*-
"""speed_bench.py — 训练步速提速实验（GPU 空闲时运行；显存占用 > 8GB 或有 train_ab 在跑则拒绝运行）

每种方式都与 eager 做严格的数值一致性检验：同初始权重、同批次序列、含锚定项（与真实循环逐项相同），
比对前 N_CHECK 步 loss 轨迹 + 第 N_CHECK 步后同一个参数张量。

模式：
  eager           现状：autocast bf16 + 逐步 Python 发射（含同代码两次运行的噪声底）
  scaling         eager 在 bs ∈ {1,2,4,8,16,32} 下的步时：bs1→bs8 几乎不涨 = 存在固定的 CPU 发射底线；
                  步时明显超过底线的 batch 规模起，瓶颈在 GPU
  profile         torch.profiler 剖析 eager（bs16 与 bs32）：GPU 上 kernel 自耗时合计 / 步、每步 kernel 数
  compile         torch.compile(包住 forward_loss 的函数，仅 bs32) —— 注意 forward_loss 走 _hidden 而非 forward，
                  torch.compile(model) 不会被训练路径用到
  reduce-overhead torch.compile(..., mode='reduce-overhead'，仅 bs32)
  ce-chunk        融合交叉熵分块大小 256/1024/4096/12288（仅 bs32）：数学不变，测步时与 loss 轨迹差异
  ce-chunk-long   分块 256 对 4096 各跑 600 步同批次序列，比 loss 曲线（判读标准写在代码里，先于结果）
  cuda-graph      手工捕获"前向+反向+锚定+裁剪+优化器"整步（AdamW capturable，lr 为 CUDA 张量；bs16 与 bs32）
                  注意：目前捕获会失败——FusedCrossEntropy.backward 里有 float(g) 主机同步；且 bs16/32 实测
                  GPU 忙碌占比 98–99%，图捕获的理论上限只有 1–2%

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
BS_LIST = (1, 2, 4, 8, 16, 32)        # scaling 扫描
FIX_BS = (16, 32)                     # profile / cuda-graph 的测试规模（32 = 真实训练配置）
COMP_BS = (32,)                       # compile 类模式的测试规模
modes = sys.argv[1:] or ['eager', 'scaling', 'profile', 'compile', 'reduce-overhead', 'cuda-graph']

torch.manual_seed(2024)
stream = load_stream(DATA).cuda()
val = stream[-200_000:]
val_win = val.unfold(0, L + 1, 1)            # (N, L+1) 窗口视图，与 train_ab 的 train_win 同构
g = torch.Generator().manual_seed(7)
N_LONG = 600                                  # ce-chunk-long：两种分块各跑的步数
B = {}
for bs in set(BS_LIST) | set(FIX_BS) | set(COMP_BS):
    out = []
    for _ in range(N_LONG if ('ce-chunk-long' in modes and bs == 32) else N_ALL):
        idx = torch.randint(0, val_win.shape[0], (bs,), generator=g).cuda()
        batch = torch.index_select(val_win, 0, idx).contiguous()       # (bs, L+1)
        out.append((batch[:, :-1].contiguous(), batch[:, 1:].contiguous()))
    B[bs] = out
del stream, val, val_win
gc.collect()
torch.cuda.empty_cache()
for bs in B:                                  # 形状自检：批次必须是 (bs, L)
    assert B[bs][0][0].shape == (bs, L) and B[bs][0][1].shape == (bs, L), (bs, B[bs][0][0].shape)
print('batches: %s' % {bs: len(B[bs]) for bs in sorted(B)}, flush=True)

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


def timed(fn, first, label, bs, keep=True):
    torch.cuda.synchronize()
    c0, t0 = cpu_seconds(), time.time()
    for i in range(first, first + N_TIME):
        fn(i)
    torch.cuda.synchronize()
    dt, dc = time.time() - t0, cpu_seconds() - c0
    ms = dt / N_TIME * 1e3
    if keep:
        eager_ms[bs] = ms
    print('%-18s %6.1f ms/step | %5.2f 万 tok/s | CPU %3.0f%% of one core' % (
        label, ms, bs * L * N_TIME / dt / 1e4, dc / dt * 100), flush=True)
    return ms


def reference(bs, capturable=False):
    m, o, anc = fresh(capturable)
    ref = [step_body(m, o, anc, *B[bs][i]).item() for i in range(N_CHECK)]
    ref_p = getp(m).clone()
    del m, o, anc
    gc.collect()
    torch.cuda.empty_cache()
    return ref, ref_p


def report_diff(name, bs, ref, ref_p, got, m, extra=''):
    dl = max(abs(a - b) for a, b in zip(ref, got))
    dp = (ref_p - getp(m)).abs().max().item()
    print('   bs%-2d %-14s loss 最大差 %.2e | 第 %d 步后 %s 最大差 %.2e（尺度 %.3f）%s' % (
        bs, name, dl, N_CHECK, PROBE_KEY.split('.')[-2], dp, ref_p.abs().max().item(), extra), flush=True)


CATS = [
    ('GEMM (mm/bmm/addmm)', ('aten::mm', 'aten::bmm', 'aten::addmm', 'aten::matmul')),
    ('FLA chunked delta rule', ('ChunkGatedDeltaRuleFunction', 'chunk_', 'prepare_wy', 'recompute_w_u', 'solve_tril',
                                'fwd_prepare', 'wy_repr', 'l2norm_fwd', 'state_passing', 'cumsum_kernel')),
    ('decay scan', ('DecayScanFn', '_decay_', 'decay_')),
    ('fused CE', ('FusedCrossEntropy', 'cross_entropy', '_fused_ce')),
    ('gen_model fused', ('gen_model',)),
    ('optimizer', ('Optimizer.step', '_foreach', 'adam', 'Adam')),
    ('cast/copy/layout', ('aten::_to_copy', 'aten::copy_', 'aten::to', 'aten::contiguous', 'aten::clone', 'aten::cat',
                          'aten::stack', 'aten::pad', 'aten::repeat', 'Memcpy', 'memcpy')),
    ('embedding/index', ('aten::embedding', 'aten::index', 'aten::gather', 'embedding_backward')),
    ('elementwise/reduction', ('aten::mul', 'aten::add', 'aten::div', 'aten::sub', 'aten::pow', 'aten::sum', 'aten::mean',
                               'aten::rsqrt', 'aten::sigmoid', 'aten::silu', 'aten::neg', 'aten::exp', 'aten::log', 'aten::sqrt',
                               'aten::where', 'aten::clamp', 'aten::maximum', 'aten::minimum', 'aten::norm', 'aten::softplus',
                               'aten::erf', 'aten::gelu', 'aten::tanh', 'aten::fill', 'aten::zero', 'aten::einsum',
                               'aten::masked', 'aten::abs', 'aten::lerp', 'aten::reciprocal', 'aten::cumsum', 'aten::sort',
                               'aten::amax', 'aten::amin', 'aten::max', 'aten::min', 'aten::argmax', 'aten::tile',
                               'aten::eq', 'aten::ge', 'aten::gt', 'aten::le', 'aten::lt', 'aten::any', 'aten::all')),
    ('memset', ('cudaMemset', 'Memset')),
    ('driver wait (WSL)', ('Command Buffer',)),
]


def categorize(name):
    for c, keys in CATS:
        if any(k in name for k in keys):
            return c
    return 'other'


for mode in modes:
    print('=== %s ===' % mode, flush=True)
    t0 = time.time()
    if mode == 'eager':
        for bs in FIX_BS:
            ref, ref_p = reference(bs)
            if bs == FIX_BS[0]:
                print('   参照 loss（前 %d 步）: %s' % (N_CHECK, ' '.join('%.5f' % v for v in ref)), flush=True)
            m, o, anc = fresh()
            again = [step_body(m, o, anc, *B[bs][i]).item() for i in range(N_CHECK)]
            report_diff('eager 重跑', bs, ref, ref_p, again, m, '  ← 噪声底（同代码两次运行）')

            def eager(i, m=m, o=o, anc=anc, bs=bs):
                step_body(m, o, anc, *B[bs][i])
            for i in range(N_CHECK, N_CHECK + N_WARM):
                eager(i)
            timed(eager, N_CHECK + N_WARM, 'eager bs%d' % bs, bs)
            del m, o, anc
            gc.collect()
            torch.cuda.empty_cache()

    elif mode == 'scaling':
        for bs in BS_LIST:
            m, o, anc = fresh()

            def sc(i, m=m, o=o, anc=anc, bs=bs):
                step_body(m, o, anc, *B[bs][i])
            for i in range(N_WARM):
                sc(i)
            timed(sc, N_WARM, 'eager bs%d' % bs, bs)
            del m, o, anc
            gc.collect()
            torch.cuda.empty_cache()
        floor = eager_ms[1]
        print('   CPU 发射底线（bs1 步时，计算量可忽略）≈ %.0f ms/步' % floor, flush=True)
        print('   bs1 步时是 bs16 的 %.0f%%，是 bs32 的 %.0f%%' % (
            floor / eager_ms[16] * 100, floor / eager_ms[32] * 100), flush=True)
        print('   bs32 步时 %.0f ms − 发射底线 %.0f ms = %.0f ms 只能是 GPU 执行时间（发射开销即使归零也只能省掉底线以内的部分）'
              % (eager_ms[32], floor, eager_ms[32] - floor), flush=True)
        big = [b for b in BS_LIST if eager_ms[b] > floor * 1.15]
        if len(big) >= 2:
            a, b = big[0], big[-1]
            print('   GPU 受限段（bs%d→bs%d）边际成本 %.3f ms / 1000 token；按此边际成本外推的 bs32 纯 GPU 时间 %.0f ms'
                  % (a, b, (eager_ms[b] - eager_ms[a]) / (b - a) / L * 1e3,
                     (eager_ms[b] - eager_ms[a]) / (b - a) * 32), flush=True)

    elif mode == 'profile':
        from torch.profiler import ProfilerActivity, profile
        for bs in FIX_BS:
            m, o, anc = fresh()

            def pr(i, m=m, o=o, anc=anc, bs=bs):
                step_body(m, o, anc, *B[bs][i])
            for i in range(N_CHECK + N_WARM):
                pr(i)
            wall = timed(pr, N_CHECK + N_WARM, 'eager bs%d' % bs, bs)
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

            def is_dev(e):
                return 'CUDA' in str(getattr(e, 'device_type', ''))

            cpu_ms = sum(e.self_cpu_time_total for e in ka if not is_dev(e)) / N_PROF / 1e3
            if ProfilerActivity.CUDA in acts:
                # 只对 device 类条目求和：CPU 算子行的 Self CUDA 已含它发射的 kernel，全部相加会重复计数
                gpu_ms = sum(dev_us(e) for e in ka if is_dev(e)) / N_PROF / 1e3
                nk = sum(e.count for e in ka if is_dev(e)) / N_PROF
                print('   [bs%d] 剖析 %d 步：GPU 上 kernel 时间合计 %.1f ms/步 | kernel %.0f 个/步 | CPU 侧合计 %.1f ms/步（含剖析开销）'
                      % (bs, N_PROF, gpu_ms, nk, cpu_ms), flush=True)
                print('   [bs%d] 未剖析步时 %.1f ms → GPU 忙碌占比 %.0f%%，步内 GPU 空闲 ≈ %.0f ms' % (
                    bs, wall, gpu_ms / wall * 100, wall - gpu_ms), flush=True)
                # 按类别汇总：只看 CPU 类条目，其 Self CUDA = 它发射的 kernel 时间（不含子算子）
                cat_ms, cat_n = {}, {}
                for e in ka:
                    if is_dev(e) or dev_us(e) == 0:
                        continue
                    c = categorize(e.key)
                    cat_ms[c] = cat_ms.get(c, 0) + dev_us(e) / N_PROF / 1e3
                    cat_n[c] = cat_n.get(c, 0) + e.count / N_PROF
                tot = sum(cat_ms.values())
                print('   [bs%d] GPU 时间按类别（ms/步 | 占比 | 发射次数/步）：' % bs, flush=True)
                for c, v in sorted(cat_ms.items(), key=lambda kv: -kv[1]):
                    print('      %-30s %7.1f ms | %5.1f%% | %6.0f 次' % (c, v, v / tot * 100, cat_n[c]), flush=True)
                print('   [bs%d] （类别合计 %.1f ms；kernel 合计 %.1f ms）' % (bs, tot, gpu_ms), flush=True)
                key = 'self_device_time_total' if hasattr(ka[0], 'self_device_time_total') else 'self_cuda_time_total'
                print(ka.table(sort_by=key, row_limit=25))
            else:
                print('   [bs%d] 剖析 %d 步（仅 CPU）：CPU 侧合计 %.1f ms/步（含剖析开销）' % (bs, N_PROF, cpu_ms), flush=True)
            print(ka.table(sort_by='self_cpu_time_total', row_limit=20), flush=True)
            del m, o, anc
            gc.collect()
            torch.cuda.empty_cache()

    elif mode == 'ce-chunk':
        # 融合交叉熵的分块大小：数学不变（只是求和/矩阵乘的分块顺序变），测步时与 loss 轨迹差异
        base = None
        for ck in (256, 1024, 4096, 12288):
            m, o, anc = fresh()
            assert hasattr(m, 'ce_chunk'), 'model has no ce_chunk attribute'
            m.ce_chunk = ck

            def ckc(i, m=m, o=o, anc=anc):
                return step_body(m, o, anc, *B[32][i])
            got = [ckc(i).item() for i in range(N_CHECK)]
            if base is None:
                base = got
            for i in range(N_CHECK, N_CHECK + N_WARM):
                ckc(i)
            ms = timed(ckc, N_CHECK + N_WARM, 'ce_chunk=%d bs32' % ck, 32, keep=(ck == 256))
            print('   [bs32] ce_chunk=%-5d loss %s | 相对 256 的 loss 最大差 %.2e | 相对 256 的步时 ×%.2f' % (
                ck, ' '.join('%.5f' % v for v in got), max(abs(a - b) for a, b in zip(base, got)),
                ms / eager_ms[32]), flush=True)
            del m, o, anc
            gc.collect()
            torch.cuda.empty_cache()

    elif mode == 'ce-chunk-long':
        # 600 步同批次序列对照（常数 lr 3e-4）。判读标准（先于结果写下）：末 300 步 |Δloss| 均值 < 0.01，
        # 且带符号均值 |·| < 0.003（无系统性偏向）。两条曲线数学等价，差异只来自浮点求和顺序及其后的轨迹分化。
        curves, tms = {}, {}
        for ck in (256, 4096):
            m, o, anc = fresh()
            m.ce_chunk = ck
            ls = []
            t1 = time.time()
            for i in range(N_LONG):
                ls.append(step_body(m, o, anc, *B[32][i]).item())
            tms[ck] = (time.time() - t1) / N_LONG * 1e3
            curves[ck] = ls
            print('   [bs32] ce_chunk=%-5d %d 步：%.0f ms/step（含每步 .item() 同步）| 末 100 步均值 %.4f | 首步 %.5f 末步 %.5f'
                  % (ck, N_LONG, tms[ck], sum(ls[-100:]) / 100, ls[0], ls[-1]), flush=True)
            del m, o, anc
            gc.collect()
            torch.cuda.empty_cache()
        d = [b - a for a, b in zip(curves[256], curves[4096])]
        for lo, hi in ((0, 50), (50, 150), (150, 300), (300, N_LONG)):
            seg = d[lo:hi]
            print('   步 %3d–%3d：Δloss(4096−256) 均值 %+.5f | |Δ| 均值 %.5f | |Δ| 最大 %.5f' % (
                lo, hi, sum(seg) / len(seg), sum(abs(x) for x in seg) / len(seg), max(abs(x) for x in seg)), flush=True)
        last = d[300:]
        m_abs = sum(abs(x) for x in last) / len(last)
        m_sgn = sum(last) / len(last)
        ok = m_abs < 0.01 and abs(m_sgn) < 0.003
        print('   → 判读：%s（标准：末 300 步 |Δ| 均值 < 0.01 且带符号均值 |·| < 0.003）' % (
            '等价' if ok else '!! 不满足等价标准，需人工复核'), flush=True)

    elif mode in ('compile', 'reduce-overhead'):
        for bs in COMP_BS:
            ref, ref_p = reference(bs)
            m, o, anc = fresh()
            cfl = None
            try:
                cfl = torch.compile(lambda a, b, fused_ce=True: m.forward_loss(a, b, fused_ce=fused_ce),
                                    mode='reduce-overhead' if mode == 'reduce-overhead' else None)

                def cs(i, m=m, o=o, anc=anc, bs=bs, cfl=cfl):
                    return step_body(m, o, anc, *B[bs][i], fl=cfl)
                tc = time.time()
                got = [cs(i).item() for i in range(N_CHECK)]
                n_graphs = None
                try:
                    from torch._dynamo.utils import counters
                    n_graphs = dict(counters['stats']).get('unique_graphs')
                except Exception:
                    pass
                report_diff(mode, bs, ref, ref_p, got, m, '  | 编译+前 %d 步 %.0fs | 唯一图数量 %s' % (
                    N_CHECK, time.time() - tc, n_graphs))
                for i in range(N_CHECK, N_CHECK + N_WARM):
                    cs(i)
                ms = timed(cs, N_CHECK + N_WARM, mode + ' bs%d' % bs, bs, keep=False)
                print('   [bs%d] 相对 eager %.1f ms：×%.2f' % (bs, eager_ms.get(bs, float('nan')), ms / eager_ms[bs] if bs in eager_ms else float('nan')),
                      flush=True)
            except Exception:
                traceback.print_exc()
                print('   [bs%d] %s FAILED (see traceback above)' % (bs, mode), flush=True)
            del m, o, anc
            del cfl
            gc.collect()
            torch.cuda.empty_cache()

    elif mode == 'cuda-graph':
        for bs in FIX_BS:
            ref, ref_p = reference(bs, capturable=True)
            m = o = anc = graph = None
            try:
                m, o, anc = fresh(capturable=True)
                lr_t = o.param_groups[0]['lr']
                assert isinstance(lr_t, torch.Tensor), 'capturable AdamW should hold the lr tensor'
                x_s = torch.zeros(bs, L, dtype=torch.long, device=DEV)
                y_s = torch.zeros(bs, L, dtype=torch.long, device=DEV)
                lr_t.zero_()                                   # 预热 lr=0：权重不变
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for i in range(8):
                        x_s.copy_(B[bs][i][0])
                        y_s.copy_(B[bs][i][1])
                        step_body(m, o, anc, x_s, y_s)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()                     # 预热的激活内存还留在缓存池里；图有独立内存池，不清理会双份占显存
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

                def rp(i, bs=bs):
                    x_s.copy_(B[bs][i][0])
                    y_s.copy_(B[bs][i][1])
                    graph.replay()
                got = []
                for i in range(N_CHECK):
                    rp(i)
                    torch.cuda.synchronize()
                    got.append(loss_s.item())
                report_diff(mode, bs, ref, ref_p, got, m, '  | 预热期间权重漂移 %.1e' % dw)
                for i in range(N_CHECK, N_CHECK + N_WARM):
                    rp(i)
                ms = timed(rp, N_CHECK + N_WARM, 'cuda-graph bs%d' % bs, bs, keep=False)
                print('   [bs%d] 相对 eager %.1f ms：×%.2f' % (bs, eager_ms.get(bs, float('nan')), ms / eager_ms[bs] if bs in eager_ms else float('nan')),
                      flush=True)
            except Exception:
                graph = None                              # 捕获失败的图仍占着私有内存池，先释放再继续
                traceback.print_exc()
                print('   [bs%d] cuda-graph FAILED (see traceback above)' % bs, flush=True)
            del m, o, anc, graph
            gc.collect()
            torch.cuda.empty_cache()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print('   (%s 总用时 %.0fs)' % (mode, time.time() - t0), flush=True)

print('eager ms/step by bs:', {k: round(v, 1) for k, v in eager_ms.items()}, flush=True)
print('SPEED BENCH DONE', flush=True)
