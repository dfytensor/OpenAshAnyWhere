# -*- coding: utf-8 -*-
"""profile_state_cost2.py — profile_state_cost.py 的续篇，只重做那次没跑成的两件事（只读诊断，不写 checkpoint、不改模型）。
   那一次：A（步时）与 B（逐 kernel 拆分）有效；C 节在 dmk 上第一次调用 FLA 时报 CUDA driver error: device not ready，
   之后的数字（C 的 FLOP、D 的 FLA 单独计时）作废。本脚本不再用 TorchDispatchMode，每次只驻留一个模型，带看门狗。
   F. 只量 FLA 状态内核（12288 token = 32 × 384，按各模型在模型里的调用方式）；另加一个只计时、不改模型的主记忆 bf16 入对照
   G. 矩阵乘按形状记账（torch.profiler record_shapes）：完整前向 + 反向，形状里含词表维的记为 LM 头 / 交叉熵，其余记为主体
输出写 profile_state_cost2.out。GPU 空闲时约 3 分钟。
"""
import collections
import os
import statistics
import sys
import threading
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
STAGE = {'name': 'init', 'deadline': time.time() + 300}


def log(*a):
    print('[%6.1fs]' % (time.time() - T0), *a, flush=True)


def stage(name, limit=300):
    STAGE['name'], STAGE['deadline'] = name, time.time() + limit
    log('--- stage:', name)


def sane(tag):
    try:
        x = torch.ones(64, 64, device=DEV)
        assert float((x @ x).sum().item()) == 262144.0
    except Exception as e:                                         # noqa: BLE001
        print('SANITY FAIL after %s: %s' % (tag, repr(e)[:200]), flush=True)
        os._exit(4)


def watchdog():
    while True:
        time.sleep(2)
        try:
            res = torch.cuda.memory_reserved()
        except Exception as e:                                     # noqa: BLE001
            print('WATCHDOG: cuda query failed in %s: %s' % (STAGE['name'], repr(e)[:160]), flush=True)
            os._exit(5)
        if res > 20 * 2 ** 30:
            print('WATCHDOG: reserved %.1f GB in stage %s -> abort' % (res / 2 ** 30, STAGE['name']), flush=True)
            os._exit(5)
        if time.time() > STAGE['deadline']:
            print('WATCHDOG: stage %s exceeded its time limit -> abort' % STAGE['name'], flush=True)
            os._exit(6)


threading.Thread(target=watchdog, daemon=True).start()
torch.manual_seed(2024)
print('torch %s | %s | flags: OPENASH_CE_BF16_BWD=%s OPENASH_TRITON_FUSE=%s' % (
    torch.__version__, torch.cuda.get_device_name(0), os.environ.get('OPENASH_CE_BF16_BWD'),
    os.environ.get('OPENASH_TRITON_FUSE')))
sane('start')


def state_flops_per_token(heads, K, V, layers, C=64):
    """分块形式（块长 C）每个 token 每个头的乘加：前向约 3·K·V + 2C·(K+V)，反向约为前向的 2 倍。解析估计，误差约 ±30%。"""
    return layers * heads * (3 * K * V + 2 * C * (K + V)) * 2 * 3


# ----------------------------------------------------------------------------------------------
# F. 只量 FLA 状态内核
# ----------------------------------------------------------------------------------------------


def fla_only(style, H, K, V, layers, iters=8):
    """'main'：dmk 主记忆的调用方式（fp32 入、核外归一化、g 为对数衰减）
      'main_bf16'：同上但 bf16 入（只计时；数值未验证，模型里没有这条路径）
      'side'：dmk 侧记忆的调用方式（bf16 入、核内归一化）
      'gdn'：FLA 官方 GDN 层的调用方式（bf16 入、核内归一化 / sigmoid / 门控、state_v_first）"""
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
        kw = dict(use_qk_l2norm_in_kernel=False)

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
    del q, k, v, g, beta, kw
    return statistics.median(ts), ts[0]


print('=== F. 只量 FLA 状态内核（chunk_gated_delta_rule 前向 + 反向，12288 token = 32 × 384，中位数 / 最小值）===')
print('%-30s %8s %8s %11s %16s %14s' % ('调用', 'ms 中位', 'ms 最小', 'TFLOP/s', '状态 浮点/序列', 'FLOP/步 GFLOP'))
try:
    for lab, style, H, K, V, layers in (
            ('dmk 主记忆（fp32 入）', 'main', 8, 240, 240, 7),
            ('dmk 主记忆（bf16 入，仅计时）', 'main_bf16', 8, 240, 240, 7),
            ('dmk 侧记忆（bf16 入）', 'side', 4, 96, 96, 7),
            ('GDN（bf16 入，官方层）', 'gdn', 6, 256, 512, 5)):
        stage('F ' + lab, 240)
        med, mn = fla_only(style, H, K, V, layers)
        fl = state_flops_per_token(H, K, V, layers)
        print('%-30s %8.1f %8.1f %11.2f %16s %14.1f' % (
            lab, med, mn, fl * 32 * 384 / (med * 1e-3) / 1e12, f'{layers * H * K * V:,}', fl * 32 * 384 / 1e9))
        sane(lab)
    torch.cuda.empty_cache()
except BaseException:                                              # noqa: BLE001
    traceback.print_exc()
    os._exit(4)

# ----------------------------------------------------------------------------------------------
# G. 矩阵乘按形状记账
# ----------------------------------------------------------------------------------------------
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
win = torch.stack([stream[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
X, Y = win[:, :-1].contiguous(), win[:, 1:].contiguous()
del stream, win
N = X.shape[0] * X.shape[1]
log('batch ready:', N, 'tokens')
GEMM_OPS = ('aten::mm', 'aten::addmm', 'aten::bmm', 'aten::baddbmm')


def gemm_flops(op, sh):
    try:
        if op == 'aten::mm':
            M, K = int(sh[0][-2]), int(sh[0][-1])
            Nn = int(sh[1][-1])
            return 2 * M * Nn * K
        if op == 'aten::addmm':
            M, K = int(sh[1][-2]), int(sh[1][-1])
            Nn = int(sh[2][-1])
            return 2 * M * Nn * K
        if op in ('aten::bmm', 'aten::baddbmm'):
            Bb, M, K = int(sh[0][0]), int(sh[0][1]), int(sh[0][2])
            Nn = int(sh[1][2])
            return 2 * Bb * M * Nn * K
    except Exception:                                              # noqa: BLE001
        return None
    return None


print()
print('=== G. 矩阵乘按形状记账（完整前向 + 反向，不含优化器；2 步平均）===')
RES_G = {}
for key in ('dmk', 'gdn'):
    stage('G ' + key, 300)
    try:
        torch.manual_seed(2024)
        m = build('v53dmk' if key == 'dmk' else 'gdn').to(DEV)
        m.train()
        m.zero_grad(set_to_none=True)

        def body():
            with AC:
                loss, _ = m.forward_loss(X, Y, fused_ce=True)
            loss.backward()
        for _ in range(3):
            body()
            m.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(2):
                body()
                m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        agg = collections.OrderedDict()
        for ev in prof.events():
            op = ev.name
            if op not in GEMM_OPS:
                continue
            sh = [tuple(int(d) for d in s) if isinstance(s, (list, tuple)) else s for s in (ev.input_shapes or [])]
            ks = getattr(ev, 'kernels', None) or []
            kname = str(ks[0][0]) if ks else '?'
            kus = sum(float(k[-1]) for k in ks if len(k) >= 3)
            fl = gemm_flops(op, ev.input_shapes or [])
            flat = [d for s in (ev.input_shapes or []) if isinstance(s, (list, tuple)) for d in s]
            head = VOC in flat
            k = (head, op, str(sh), kname[:70])
            a = agg.setdefault(k, [0, 0.0, 0.0, fl or 0])
            a[0] += 1
            a[2] += kus
            if fl:
                a[3] = fl
        tot = {'head': [0.0, 0.0], 'body': [0.0, 0.0]}
        for (head, op, shs, kname), (cnt, _, kus, fl) in agg.items():
            tot['head' if head else 'body'][0] += kus / 1e3 / 2
            tot['head' if head else 'body'][1] += cnt * fl / 2
        RES_G[key] = tot
        print()
        print('--- %s（%d token）---' % (key, N))
        print('  %-7s %6s  %-12s %-46s %-34s %9s %9s' % ('ms/步', '次数', '算子', '形状', 'kernel', 'GFLOP/步', 'TFLOP/s'))
        for (head, op, shs, kname), (cnt, _, kus, fl) in sorted(agg.items(), key=lambda x: -x[1][2])[:16]:
            print('  %7.2f %6.1f  %-12s %-46s %-34s %9.1f %9.1f%s' % (
                kus / 1e3 / 2, cnt / 2, op.replace('aten::', ''), shs[:46], kname[:34], cnt * fl / 2 / 1e9,
                (cnt * fl / 2) / (kus / 1e3 / 2 * 1e-3) / 1e12 if kus else 0.0, '  ← LM头/CE' if head else ''))
        for part, lab in (('body', '主体矩阵乘'), ('head', 'LM 头 + 交叉熵的矩阵乘')):
            ms, fl = tot[part]
            print('  %s：%.1f ms/步（%.1f%% 的 342.0 / 128.9 ms 步时）| %.1f GFLOP/步 = %.1f MFLOP/token | %.1f TFLOP/s' % (
                lab, ms, ms / (342.0 if key == 'dmk' else 128.9) * 100, fl / 1e9, fl / N / 1e6, fl / (ms * 1e-3) / 1e12 if ms else 0.0))
        unknown = sum(1 for (head, op, shs, kname), (cnt, _, kus, fl) in agg.items() if fl == 0)
        if unknown:
            print('  形状无法解析的矩阵乘种类：%d' % unknown)
        del m, prof, agg
        m = None
        torch.cuda.empty_cache()
        sane('G ' + key)
    except BaseException:                                          # noqa: BLE001
        traceback.print_exc()
        os._exit(4)

print()
print('=== 汇总（12288 token/步，窗长 384）===')
for key in ('gdn', 'dmk'):
    wall = 128.9 if key == 'gdn' else 342.0
    b, h = RES_G[key]['body'], RES_G[key]['head']
    print('%s：步时 %.1f ms | 主体矩阵乘 %.1f ms（%.1f MFLOP/token）| LM 头 + CE 矩阵乘 %.1f ms（%.1f MFLOP/token）' % (
        key, wall, b[0], b[1] / N / 1e6, h[0], h[1] / N / 1e6))
print('PROFILE STATE COST 2 DONE')
