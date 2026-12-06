# -*- coding: utf-8 -*-
"""profile_state_cost.py — 回答「dmk 的训练步为什么比 GDN 慢约 2.8 倍，状态大小在其中占多少」。
   只读诊断：不写 checkpoint、不改模型。dmk 的两个加速项与 LC 链相同（OPENASH_CE_BF16_BWD=1、OPENASH_TRITON_FUSE=1）。
   A. 同进程交替计时：dmk 对 GDN，同每步 token 数
      窗长 384：6144 / 12288 / 24576 / 49152；窗长 2048：12288（LC-1 的配置）。每档两轮、先后顺序对调，抵消跨运行漂移
   B. 逐 kernel 拆分（窗长 384、12288 token/步）：只对 kernel 行的 self device time 求和（算子行与其 kernel 不重复计数）
   C. FLOP 记账：模型主体（不含 LM 头）用 torch 的 FlopCounterMode 量；LM 头 + 交叉熵、状态内核按解析式
   D. 只量 FLA 状态内核本身（同样的 token 数，按各模型在模型里的调用方式）
   E. 状态大小的账：从两个模型里直接读出每序列的状态浮点数；解码时的读写流量与并发容量只做算术，不实测
输出写 profile_state_cost.out；逐 kernel 明细写 profile_state_cost_kernels_<模型>.tsv。GPU 空闲时约 6 分钟。
"""
import collections
import os
import statistics
import sys
import time
import traceback

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402

DEV = 'cuda'
HID, VOC = 768, 23004
AC = torch.autocast('cuda', dtype=torch.bfloat16)
T0 = time.time()


def log(*a):
    print('[%6.1fs]' % (time.time() - T0), *a, flush=True)


def gb():
    return torch.cuda.max_memory_allocated() / 2 ** 30


torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
log('stream loaded:', f'{stream.numel():,}', 'tokens')


def make_micros(bs, accum, L, off):
    """与 profile_step.py 同样的取窗方式（窗长 384 步距 500）；累积时每个微批取不同窗口。"""
    stride = 500 if L <= 384 else 2200
    out = []
    for i in range(accum):
        s0 = 1000 + off + i * bs * stride
        win = torch.stack([stream[s:s + L + 1] for s in range(s0, s0 + bs * stride, stride)]).to(DEV)
        assert win.shape == (bs, L + 1), tuple(win.shape)
        out.append((win[:, :-1].contiguous(), win[:, 1:].contiguous()))
    return out


ARCH = {'dmk': 'v53dmk', 'gdn': 'gdn'}
CACHE = {}


def get(key):
    if key not in CACHE:
        torch.manual_seed(2024)
        m = build(ARCH[key]).to(DEV)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
        CACHE[key] = (m, opt)
        torch.cuda.synchronize()
        log('built', key, f'{sum(p.numel() for p in m.parameters()):,}', 'params')
    return CACHE[key]


def train_step(m, opt, micros):
    """与训练循环相同：zero_grad → （autocast）forward_loss → backward → clip → AdamW。"""
    opt.zero_grad(set_to_none=True)
    n = len(micros)
    for X, Y in micros:
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        (loss / n).backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()


def time_block(key, micros, warm, iters):
    m, opt = get(key)
    for _ in range(warm):
        train_step(m, opt, micros)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    evs[0].record()
    for i in range(iters):
        train_step(m, opt, micros)
        evs[i + 1].record()
    torch.cuda.synchronize()
    ts = sorted(evs[i].elapsed_time(evs[i + 1]) for i in range(iters))
    return statistics.median(ts), ts[0]


# ----------------------------------------------------------------------------------------------
# A. 同每步 token 数的步时
# ----------------------------------------------------------------------------------------------
print('=== A. 同进程交替计时：dmk（两个加速项开）对 GDN，同每步 token 数（中位数，两轮均值）===')
print('flags: OPENASH_CE_BF16_BWD=%s OPENASH_TRITON_FUSE=%s' % (
    os.environ.get('OPENASH_CE_BF16_BWD'), os.environ.get('OPENASH_TRITON_FUSE')))
print('torch %s | %s' % (torch.__version__, torch.cuda.get_device_name(0)))
CONFIGS = [  # 标签, 窗长, 每步 token 数, dmk 微批, dmk 累积, GDN 微批, GDN 累积（与 LC 链相同）
    ('L384', 384, 6144, 16, 1, 16, 1),
    ('L384', 384, 12288, 32, 1, 32, 1),
    ('L384', 384, 24576, 32, 2, 64, 1),
    ('L384', 384, 49152, 32, 4, 64, 2),
    ('L2048', 2048, 12288, 6, 1, 6, 1),
]
ITERS = {6144: 10, 12288: 10, 24576: 8, 49152: 6}
resA = {}
for lab, L, tok, dbs, dac, gbs, gac in CONFIGS:
    dm, gm = make_micros(dbs, dac, L, 0), make_micros(gbs, gac, L, 700000)
    acc = {'dmk': [], 'gdn': []}
    for rnd in range(2):
        for key in (('gdn', 'dmk') if rnd == 0 else ('dmk', 'gdn')):
            torch.cuda.empty_cache()
            med, mn = time_block(key, dm if key == 'dmk' else gm, 3, ITERS[tok])
            acc[key].append(med)
            log('A', lab, tok, key, 'round', rnd, 'median %.1f ms  min %.1f ms  peak %.2f GB' % (med, mn, gb()))
    resA[(lab, tok)] = (statistics.mean(acc['dmk']), statistics.mean(acc['gdn']), acc)
    del dm, gm
print()
print('%-6s %9s | %17s | %17s | %7s | %12s | %12s | %10s' % (
    '窗长', 'token/步', 'dmk ms/步 (两轮)', 'GDN ms/步 (两轮)', '步时比', 'dmk ns/token', 'GDN ns/token', '每 token 比'))
for (lab, tok), (d, g, acc) in resA.items():
    print('%-6s %9d | %8.1f %8.1f | %8.1f %8.1f | %7.2f | %12.1f | %12.1f | %10.2f' % (
        lab, tok, acc['dmk'][0], acc['dmk'][1], acc['gdn'][0], acc['gdn'][1], d / g,
        d * 1e6 / tok, g * 1e6 / tok, d / g))

# ----------------------------------------------------------------------------------------------
# B. 逐 kernel 拆分
# ----------------------------------------------------------------------------------------------


def classify(k):
    s = k.lower()
    if s.startswith(('chunk_gated_delta_rule', 'chunk_fwd_kernel', 'chunk_bwd_kernel', 'l2norm', 'wy_fast',
                     'recompute_w_u', 'solve_tril', 'chunk_local_cumsum', 'recompute_fused', 'fused_recurrent',
                     'chunk_fwd_intra', 'cumsum_fwd_kernel', 'cumsum_bwd_kernel', 'chunk_scaled', 'chunk_delta')):
        return 'FLA 状态内核'
    if 'multi_tensor_apply' in s or 'fused_adam' in s or 'foreach' in s or 'adam' in s:
        return '优化器 / 梯度裁剪'
    if any(t in s for t in ('gemm', 'cutlass', 'nvjet', 'cublas', 's16816', 'sm90', 'sm_90', 'tgv', 'wgmma',
                            'ampere_', 'splitkreduce', 'gemv', 'kernel2')):
        return '矩阵乘'
    if 'memcpy' in s or 'memset' in s:
        return '拷贝 / 同步'
    if any(t in s for t in ('index_elementwise', 'embedding', 'unbucketed', 'index_func', 'bucketize', 'indexing')):
        return '嵌入 / 查表'
    if 'conv' in s or 'cudnn' in s:
        return '卷积'
    if any(t in s for t in ('reduce', 'softmax', 'norm', 'cumsum', 'scan', 'warp_reduce')):
        return '归约 / 归一化'
    if any(t in s for t in ('elementwise', 'binary', 'unary', 'copy', 'cat', 'fill', 'triu', 'tril', 'pad', 'slice',
                            'sigmoid', 'silu', 'exp', 'mul', 'add', 'index', 'gather', 'scatter', 'where', 'clamp')):
        return '逐元素 / 拼接'
    return '其他'


print()
print('=== B. 逐 kernel 拆分（窗长 384，12288 token/步，各 3 步平均；只对 kernel 行的 self device time 求和）===')
KB = {}
for key in ('gdn', 'dmk'):
    micros = make_micros(32, 1, 384, 0)
    torch.cuda.empty_cache()
    med, _ = time_block(key, micros, 1, 10)                      # 同一进程状态下这一步的墙钟
    m, opt = get(key)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            train_step(m, opt, micros)
        torch.cuda.synchronize()
    rows, cpu_rows = [], 0.0
    for r in prof.key_averages():
        sd = getattr(r, 'self_device_time_total', 0) or 0
        if sd <= 0:
            continue
        dev = str(getattr(r, 'device_type', ''))
        if 'CUDA' not in dev:
            cpu_rows += sd / 1e3 / 3                                # 不应有；有则单独报出
            continue
        rows.append([sd / 1e3 / 3, r.count / 3, r.key])
    rows.sort(key=lambda x: -x[0])
    with open('/mnt/f/OpenASH2605/profile_state_cost_kernels_%s.tsv' % key, 'w', encoding='utf-8') as f:
        f.write('ms_per_step\tcalls_per_step\tkernel\n')
        for ms, calls, name in rows:
            f.write('%.4f\t%.1f\t%s\n' % (ms, calls, name))
    tot = sum(r[0] for r in rows)
    n_launch = sum(r[1] for r in rows)
    KB[key] = (med, tot, n_launch, rows)
    print()
    print('--- %s：墙钟 %.1f ms/步 | kernel 合计 %.1f ms（GPU 忙碌 %.0f%%）| 发射 %.0f 次/步 | kernel 种类 %d | 非 CUDA 行 %.1f ms ---' % (
        key, med, tot, tot / med * 100, n_launch, len(rows), cpu_rows))
    cls = collections.Counter()
    cnt = collections.Counter()
    for ms, calls, name in rows:
        cls[classify(name)] += ms
        cnt[classify(name)] += calls
    for c, ms in cls.most_common():
        print('  %-18s %7.1f ms  %5.1f%%  发射 %5.0f 次' % (c, ms, ms / med * 100, cnt[c]))
    print('  前 30 个 kernel：')
    print('    %7s %6s  %s' % ('ms', '次数', 'kernel'))
    for ms, calls, name in rows[:30]:
        print('    %7.2f %6.1f  %s' % (ms, calls, name[:120]))
    print('  其余 ≥ 0.15 ms 的 kernel：')
    for ms, calls, name in rows[30:]:
        if ms >= 0.15:
            print('    %7.2f %6.1f  %s' % (ms, calls, name[:120]))
    del micros

# ----------------------------------------------------------------------------------------------
# C. FLOP 记账
# ----------------------------------------------------------------------------------------------


def state_flops_per_token(heads, K, V, layers, C=64):
    """分块形式（块长 C）每个 token 每个头的乘加：前向约 3·K·V（q·S、状态更新、u 的修正）+ 2C·(K+V)
    （块内两次 C×C 乘积与 WY 表示）；反向约为前向的 2 倍。解析估计，误差约 ±30%。"""
    return layers * heads * (3 * K * V + 2 * C * (K + V)) * 2 * 3


def dmk_state_floats(m):
    tot, per = 0, []
    for lay in m.decoder_layers:
        a = lay.self_attention_linear
        d = a.dm_k.weight.shape[0] // a.dm_heads
        n = a.heads * a.kv_dh * a.kv_dh + a.dm_heads * d * d + a.heads * a.d_head
        per.append(n)
        tot += n
    return tot, per


def gdn_state_floats(m):
    tot, per, conv = 0, [], 0
    for lay in m.model.model.layers:
        mx = lay.attn
        n = mx.num_heads * mx.head_k_dim * mx.head_v_dim
        per.append(n)
        tot += n
        conv += (mx.key_dim + mx.key_dim + mx.value_dim) * (mx.conv_size - 1) if hasattr(mx, 'conv_size') else 0
    return tot, per, conv


print()
print('=== C. FLOP 记账（每 token，前向 + 反向）===')
md, _ = get('dmk')
mg, _ = get('gdn')
a = md.decoder_layers[0].self_attention_linear
dm_dim = a.dm_k.weight.shape[0] // a.dm_heads
mx = mg.model.model.layers[0].attn
SHAPE = {
    'dmk': dict(layers=len(md.decoder_layers), main=(a.heads, a.kv_dh, a.kv_dh), side=(a.dm_heads, dm_dim, dm_dim)),
    'gdn': dict(layers=len(mg.model.model.layers), main=(mx.num_heads, mx.head_k_dim, mx.head_v_dim), side=None),
}
for key, sh in SHAPE.items():
    print('%s：层数 %d | 主记忆 头 %d × K %d × V %d%s' % (
        key, sh['layers'], *sh['main'],
        '' if key == 'gdn' else ' | 侧记忆 头 %d × K %d × V %d' % sh['side']))
nd, pd = dmk_state_floats(md)
ng, pg, cg = gdn_state_floats(mg)
print('每序列状态浮点数：dmk %s（每层 %s）| GDN 递归状态 %s（每层 %s）+ 卷积缓冲 %s | 比值 dmk/GDN = %.2f' % (
    f'{nd:,}', f'{pd[0]:,}', f'{ng:,}', f'{pg[0]:,}', f'{cg:,}', nd / ng))

N = 32 * 384
fc_body, fc_state = {}, {}
for key in ('gdn', 'dmk'):
    m, _ = get(key)
    X, _Y = make_micros(32, 1, 384, 0)[0]
    try:
        from torch.utils.flop_counter import FlopCounterMode
        m.zero_grad(set_to_none=True)

        def body():
            if key == 'dmk':
                return m._hidden(X, None, 0)[0]
            return m.model.model(input_ids=X).last_hidden_state
        fc = FlopCounterMode(display=False)
        with fc, AC:
            h = body()
        fwd = fc.get_total_flops()
        cnt = fc.get_flop_counts()
        fc = FlopCounterMode(display=False)
        with fc, AC:
            h = body()
            h.float().sum().backward()
        both = fc.get_total_flops()
        m.zero_grad(set_to_none=True)
        captured = both > 1.5 * fwd
        fc_body[key] = both if captured else 3 * fwd
        print('  %s 主体（不含 LM 头）前向 %.1f GFLOP/步；前向 + 反向 %s %.1f GFLOP/步 = %.1f MFLOP/token；按算子（前向）：' % (
            key, fwd / 1e9, '实测' if captured else '（反向未被计数，按 3 × 前向估）', fc_body[key] / 1e9, fc_body[key] / N / 1e6))
        flat = collections.Counter()
        if isinstance(cnt, dict):
            for k, v in cnt.items():
                flat[str(k)] += v
        else:
            for c in cnt:
                for k, v in c.items():
                    flat[str(k)] += v
        for k, v in flat.most_common(8):
            print('      %-44s %8.1f GFLOP/步  (%.1f MFLOP/token)' % (k[:44], v / 1e9, v / N / 1e6))
    except Exception:                                              # noqa: BLE001
        traceback.print_exc()
        fc_body[key] = float('nan')
    sh = SHAPE[key]
    st = state_flops_per_token(*sh['main'], sh['layers'])
    if sh['side']:
        st += state_flops_per_token(*sh['side'], sh['layers'])
    fc_state[key] = st
    del X, _Y

HEAD_PT = 6 * HID * VOC + 12 * VOC                                 # LM 头 3 次矩阵乘（前向、dX、dW）+ 交叉熵逐元素
print()
print('%-6s | %14s | %14s | %18s | %14s | %10s | %10s' % (
    '模型', '主体 MFLOP', 'LM头+CE MFLOP', '状态内核 MFLOP(解析)', '合计 MFLOP', '占峰值的', 'ns/token'))
TFLOPS_PEAK = 165.0                                                # RTX 4090 bf16 稠密理论峰值（不含稀疏）
for key in ('gdn', 'dmk'):
    body = fc_body[key] / N / 1e6
    tot = body + HEAD_PT / 1e6 + fc_state[key] / 1e6
    ms = resA[('L384', 12288)][0 if key == 'dmk' else 1]
    print('%-6s | %14.1f | %14.1f | %18.1f | %14.1f | %9.1f%% | %10.1f' % (
        key, body, HEAD_PT / 1e6, fc_state[key] / 1e6, tot,
        tot * 1e6 * N / (ms * 1e-3) / 1e12 / TFLOPS_PEAK * 100, ms * 1e6 / 12288))
print('（"占峰值的" = 合计 FLOP ÷ 实测步时 ÷ %.0f TFLOPS；它衡量的是矩阵乘之外的工作把算力利用率压到了多低）' % TFLOPS_PEAK)

# ----------------------------------------------------------------------------------------------
# D. 只量 FLA 状态内核本身
# ----------------------------------------------------------------------------------------------


def fla_only(style, H, K, V, layers, iters=6):
    """style = 'main'：dmk 主记忆的调用方式（fp32 入、核外归一化、g 为对数衰减）
              'side'：dmk 侧记忆的调用方式（bf16 入、核内归一化）
              'gdn' ：FLA 官方 GDN 层的调用方式（bf16 入、核内归一化 / sigmoid / 门控、state_v_first）"""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    B, S = 32, 384
    dt = torch.float32 if style == 'main' else torch.bfloat16
    q = torch.randn(B, S, H, K, device=DEV).to(dt).requires_grad_()
    k = torch.nn.functional.normalize(torch.randn(B, S, H, K, device=DEV), dim=-1).to(dt)
    k = k.detach().requires_grad_()
    v = k.detach().clone().requires_grad_() if V == K else torch.randn(B, S, H, V, device=DEV).to(dt).requires_grad_()
    if style == 'gdn':
        g = torch.randn(B, S, H, device=DEV).to(dt).requires_grad_()
        beta = torch.randn(B, S, H, device=DEV).to(dt).requires_grad_()
        kw = dict(use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, state_v_first=True,
                  use_gate_in_kernel=True,
                  A_log=torch.randn(H, device=DEV).requires_grad_(), dt_bias=torch.randn(H, device=DEV).requires_grad_())
    else:
        g = (-torch.rand(B, S, H, device=DEV) * 0.05).to(dt).requires_grad_()
        beta = torch.rand(B, S, H, device=DEV).to(dt).requires_grad_()
        kw = dict(use_qk_l2norm_in_kernel=(style == 'side'))

    def body():
        outs = [chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=None, output_final_state=True,
                                       **kw)[0] for _ in range(layers)]
        for o in outs:
            o.float().sum().backward()
    for _ in range(3):
        body()
    torch.cuda.synchronize()
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    evs[0].record()
    for i in range(iters):
        body()
        evs[i + 1].record()
    torch.cuda.synchronize()
    ts = sorted(evs[i].elapsed_time(evs[i + 1]) for i in range(iters))
    return statistics.median(ts)


print()
print('=== D. 只量 FLA 状态内核（chunk_gated_delta_rule 前向 + 反向，12288 token = 32 × 384，按模型里的调用方式）===')
print('%-28s %10s %12s %16s' % ('调用', '每步 ms', 'TFLOP/s', '状态 浮点/序列'))
FLA_ONLY = {}
try:
    for lab, style, sk in (
            ('dmk 主记忆（fp32 入）', 'main', 'main'), ('dmk 侧记忆（bf16 入）', 'side', 'side'),
            ('GDN（bf16 入，官方层）', 'gdn', 'main')):
        key = 'gdn' if style == 'gdn' else 'dmk'
        H, K, V = SHAPE[key][sk]
        layers = SHAPE[key]['layers']
        ms = fla_only(style, H, K, V, layers)
        fl = state_flops_per_token(H, K, V, layers)
        FLA_ONLY[lab] = ms
        print('%-28s %10.1f %12.2f %16s' % (
            lab, ms, fl * 32 * 384 / (ms * 1e-3) / 1e12, f'{layers * H * K * V:,}'))
except Exception:                                                  # noqa: BLE001
    traceback.print_exc()

# ----------------------------------------------------------------------------------------------
# E. 状态大小的账（解码部分只做算术，不实测）
# ----------------------------------------------------------------------------------------------


print()
print('=== E. 状态大小的账 ===')
BW = 1008.0                                                        # RTX 4090 显存带宽 GB/s
for key, n in (('gdn', ng + cg), ('dmk', nd)):
    mb = n * 4 / 2 ** 20
    print('%s：每序列 %s 个浮点数 = %.2f MiB（fp32）| 解码每序列每 token 读+写 %.1f MiB → 带宽下限 %.1f µs'
          ' | 10 GiB 里放得下约 %s 条序列' % (
              key, f'{n:,}', mb, 2 * mb, 2 * mb / 2 ** 10 * 1e6 / BW * 1e3, f'{int(10 * 1024 / mb):,}'))
print('（带宽下限假设实现上每个 token 把整个状态读一遍、写一遍；批 1 时实测远高于此——dmk 的解码是 40–46 ms/token，'
      '发射开销主导，与状态大小无关，见 REPORT_v35.md）')

# ----------------------------------------------------------------------------------------------
# 小结用的反事实
# ----------------------------------------------------------------------------------------------


def fla_ms(key):
    return sum(ms for ms, calls, name in KB[key][3] if classify(name) == 'FLA 状态内核')


print()
print('=== 小结 ===')
d_ms, g_ms = resA[('L384', 12288)][0], resA[('L384', 12288)][1]
fd, fg = fla_ms('dmk'), fla_ms('gdn')
print('窗长 384、12288 token/步：dmk %.1f ms 对 GDN %.1f ms（%.2f×）' % (d_ms, g_ms, d_ms / g_ms))
print('其中 FLA 状态内核：dmk %.1f ms（占 %.0f%%），GDN %.1f ms（占 %.0f%%）' % (fd, fd / d_ms * 100, fg, fg / g_ms * 100))
print('dmk 状态内核之外：%.1f ms；GDN 状态内核之外：%.1f ms（%.2f×）' % (d_ms - fd, g_ms - fg, (d_ms - fd) / (g_ms - fg)))
print('反事实（相减，假设可加）：把 dmk 的状态内核换成 GDN 的耗时，dmk 一步 = %.1f ms，仍是 GDN 的 %.2f×' % (
    d_ms - fd + fg, (d_ms - fd + fg) / g_ms))
print('PROFILE STATE COST DONE')
