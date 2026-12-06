# -*- coding: utf-8 -*-
"""test_bf16_speed.py — 两个新加速项在完整模型（v53dmk，bs32×384）上的发射前验证。GPU 空闲时约 7 分钟。
   四种配置（同一进程、同一批数据、同一份权重；allow_tf32 与 train_ab.py 一致）：
     A = 默认路径
     D = 现行链的配置：交叉熵 bf16 反向 + Triton 融合 + FLA 输入打包（v5.3-CEB / v5.3-TF / v5.4-FP）
     E = D + 主记忆送进 FLA 的 q / k / v 用 bf16（v5.5-FB，OPENASH_FLA_BF16_IN）
     F = E + 交叉熵反向的三个矩阵乘改成 bf16（v5.5-CG，OPENASH_CE_BF16_GEMM）
   0. fla_pack：bf16 产出与「fp32 产出再舍入」逐位相同；给定相同的梯度时两种产出的反向逐位相同
   1. 前向 loss：D 对 A 只差末位；E 对 D 的差来自 FLA 内部的输入精度；F 与 E 逐位相同（只改反向）
   2. 梯度：D、E、F 对 A 的相对 L2 偏差；E 对 D（FLA bf16 单独）；F 对 E（交叉熵 bf16 矩阵乘单独）
   3. 耗时：四种配置交替各 8 轮 × 4 步（完整训练步：前向 + 反向 + 裁剪 + AdamW），取第 2–8 轮的中位数
   4. 交叉熵反向矩阵乘的 kernel 名与耗时（D 对 F）
   5. 两段 384 的续块前向：E 对 D 的输出差；携带状态的类型
   6. 300 步配对训练（每步不同批）：D 与 F 各自从同一份权重出发，末 100 步的平均 loss
   运行时须设 OPENASH_TRITON_FUSE=1（导入时才会加载 fused_norm_ops / fla_pack）；开关都在脚本内切换。
"""
import statistics
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import fla_pack as FP                                              # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._fused.TRITON_OK, 'run with OPENASH_TRITON_FUSE=1 on a CUDA machine with Triton'
assert O._fpack.TRITON_OK
assert O._CE_BF16_BWD is False, 'run without OPENASH_CE_BF16_BWD (the test flips the flags itself)'
assert hasattr(O, '_FLA_BF16_IN') and hasattr(O, '_CE_BF16_GEMM'), 'open_ash_v3.py must carry the v5.5-FB / v5.5-CG patch'
torch.backends.cuda.matmul.allow_tf32 = True        # 与 train_ab.py 一致
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
T0 = time.time()


def log(*a):
    print('[%5.1fs]' % (time.time() - T0), *a, flush=True)


# ----------------------------------------------------------------------------------------------
# 0. fla_pack 的 bf16 产出
# ----------------------------------------------------------------------------------------------
torch.manual_seed(7)
B, H, S, D, DH, MH = 2, 8, 96, 240, 96, 3
qq = torch.randn(B, H, S, D, device=DEV)
c_tok = torch.randn(B, DH, S, H, device=DEV, dtype=torch.bfloat16)
kx = torch.randn(B, H, S, D - DH, device=DEV, dtype=torch.bfloat16)
log_a = (-torch.rand(B, H, S, device=DEV) * 0.05).contiguous()
beta_h = torch.rand(H, device=DEV).contiguous()
w = torch.randn(H, D, device=DEV).contiguous() * 0.05
bb = torch.randn(H, device=DEV).contiguous() * 0.1
kp = torch.randn(B, MH, D, device=DEV).contiguous()
tensors = [qq, c_tok, kx, log_a, beta_h, w, bb]
for t in tensors:
    t.requires_grad_(True)
o32 = FP.fla_pack(qq, c_tok, kx, log_a, beta_h, w, bb, kprev0=kp, mh=MH, shift=True)
o16 = FP.fla_pack(qq, c_tok, kx, log_a, beta_h, w, bb, kprev0=kp, mh=MH, shift=True, qkv_dtype=torch.bfloat16)
print('=== 0. fla_pack ===')
print('qkv dtypes:', [t.dtype for t in o16[:3]], '| g / beta / k_last dtypes:', [t.dtype for t in o16[3:]])
for i in range(3):
    assert torch.equal(o16[i], o32[i].to(torch.bfloat16)), 'bf16 output must equal the rounded fp32 output'
for i in (3, 4, 5):
    assert torch.equal(o16[i], o32[i])
print('bf16 产出 == fp32 产出再舍入：q / k / v 逐位相同；g / beta / k_last 逐位相同')
torch.manual_seed(11)
gq, gk, gv = (torch.randn(B, S, H, D, device=DEV).to(torch.bfloat16) for _ in range(3))
gg = torch.randn(B, S, H, device=DEV)
gb = torch.randn(B, S, H, device=DEV)
g32 = torch.autograd.grad(o32[:5], tensors, (gq.float(), gk.float(), gv.float(), gg, gb))      # k_last 不传梯度
g16 = torch.autograd.grad(o16[:5], tensors, (gq, gk, gv, gg, gb))
same = [torch.equal(a, b) for a, b in zip(g32, g16)]
print('给定相同梯度，两种产出的反向（qq, c_tok, kx, log_a, β_h, w, b）逐位相同：%s' % same)
assert all(same)
del qq, c_tok, kx, log_a, beta_h, w, bb, kp, tensors, o32, o16, gq, gk, gv, gg, gb, g32, g16
torch.cuda.empty_cache()

# ----------------------------------------------------------------------------------------------
# 完整模型
# ----------------------------------------------------------------------------------------------
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
batch = torch.stack([stream[s:s + 769] for s in range(1000, 1000 + 32 * 1000, 1000)]).to(DEV)   # 两段 384 + 1
X, Y = batch[:, :384], batch[:, 1:385]
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CFG = {   # CEB, TF, FP, FB, CG
    'A default': (False, False, False, False, False),
    'D chain': (True, True, True, False, False),
    'E D+fla-bf16': (True, True, True, True, False),
    'F E+ce-gemm': (True, True, True, True, True),
}


def set_cfg(name):
    O._CE_BF16_BWD, O._TRITON_FUSE, O._FUSE_FLAPACK, O._FLA_BF16_IN, O._CE_BF16_GEMM = CFG[name]


def grads(name):
    set_cfg(name)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.cuda.synchronize()
    return loss.item(), {n: p.grad.detach().clone() for n, p in named if p.grad is not None}


def rel_stats(ga, gb):
    rel = sorted(((gb[n].float() - ga[n].float()).norm().item() / max(ga[n].float().norm().item(), 1e-30), n) for n in ga)
    v = [r[0] for r in rel]
    return 'median %.2e | 90th pct %.2e | worst %.2e (%s)' % (v[len(v) // 2], v[int(len(v) * 0.9)], rel[-1][0], rel[-1][1]), rel


res = {k: grads(k) for k in CFG}
print()
print('=== 1. 前向 loss ===')
print('   ' + ' | '.join('%s %.7f' % (k, v[0]) for k, v in res.items()))
print('   D - A = %+.3e | E - D = %+.3e（FLA 内部的输入精度）| F == E bitwise: %s' % (
    res['D chain'][0] - res['A default'][0], res['E D+fla-bf16'][0] - res['D chain'][0],
    res['F E+ce-gemm'][0] == res['E D+fla-bf16'][0]))
print('=== 2. 梯度相对 L2 偏差（%d 个张量）===' % len(res['A default'][1]))
for a, b in (('A default', 'D chain'), ('A default', 'E D+fla-bf16'), ('A default', 'F E+ce-gemm'),
             ('D chain', 'E D+fla-bf16'), ('E D+fla-bf16', 'F E+ce-gemm')):
    s, rel = rel_stats(res[a][1], res[b][1])
    print('   %-12s -> %-13s %s' % (a, b, s))
    print('      受影响最大的 4 个：%s' % '; '.join('%.1e %s' % r for r in rel[-4:][::-1]))
FLA_HIT = [n for n in res['D chain'][1] if any(t in n for t in ('combined', 'q_proj', 'k_extra', 'kv_beta', 'kv_loga', 'short_conv'))]
s, _ = rel_stats({n: res['D chain'][1][n] for n in FLA_HIT}, {n: res['E D+fla-bf16'][1][n] for n in FLA_HIT})
print('   只看主记忆 FLA 的直接上游那 %d 个张量（输入投影 / β / 衰减 / 卷积；其中 combined 与 short_conv 同时也喂别的通路），E 对 D：%s' % (len(FLA_HIT), s))
del res
torch.cuda.empty_cache()

# ----------------------------------------------------------------------------------------------
# 3. 耗时
# ----------------------------------------------------------------------------------------------
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)


def run(name, n=4):
    set_cfg(name)
    for _ in range(n):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


for k in CFG:
    run(k, 3)
torch.cuda.synchronize()
times = {k: [] for k in CFG}
for r in range(8):
    for k in CFG:
        t = time.time()
        run(k, 4)
        torch.cuda.synchronize()
        times[k].append((time.time() - t) / 4 * 1e3)
med = {k: sorted(v[1:])[3] for k, v in times.items()}
print()
print('=== 3. 完整训练步耗时（AdamW，bs32×384 = 12288 token；第 2–8 轮的中位数）===')
prev = None
for k in CFG:
    print('   %-13s %6.1f ms  (%+.1f ms vs A, %+.1f%%%s)  每轮 %.1f–%.1f ms' % (
        k, med[k], med[k] - med['A default'], (med[k] / med['A default'] - 1) * 100,
        '' if prev is None else '；%+.1f ms vs 上一列' % (med[k] - prev), min(times[k][1:]), max(times[k][1:])))
    prev = med[k]
print('   对 GDN（同日同进程交替计时 129.1 ms，另一脚本）：D %.2f× → F %.2f×' % (med['D chain'] / 129.1, med['F E+ce-gemm'] / 129.1))

# ----------------------------------------------------------------------------------------------
# 4. 交叉熵反向矩阵乘的 kernel
# ----------------------------------------------------------------------------------------------
GEMM_OPS = ('aten::mm', 'aten::addmm', 'aten::bmm')


def ce_gemm_kernels(name):
    set_cfg(name)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        loss.backward()
        torch.cuda.synchronize()
    agg = {}
    for ev in prof.events():
        if ev.name not in GEMM_OPS:
            continue
        flat = [d for s_ in (ev.input_shapes or []) if isinstance(s_, (list, tuple)) for d in s_]
        if 23004 in flat:
            ks = getattr(ev, 'kernels', None) or []
            kn = str(ks[0][0]) if ks else '?'
            a = agg.setdefault(kn[:58], [0, 0.0])
            a[0] += 1
            a[1] += sum(float(k[-1]) for k in ks if len(k) >= 3) / 1e3
    for _, p in named:
        p.grad = None
    torch.cuda.empty_cache()
    return agg


print()
print('=== 4. 交叉熵反向里形状含词表维的矩阵乘（allow_tf32=True，与训练一致）===')
for k in ('D chain', 'F E+ce-gemm'):
    agg = ce_gemm_kernels(k)
    print('   %s：合计 %.1f ms' % (k, sum(v[1] for v in agg.values())))
    for kn, (cnt, ms) in sorted(agg.items(), key=lambda x: -x[1][1]):
        print('      %6.2f ms  %2d 次  %s' % (ms, cnt, kn))

# ----------------------------------------------------------------------------------------------
# 5. 续块前向
# ----------------------------------------------------------------------------------------------


def state_dtypes(st, depth=0):
    out = []
    if isinstance(st, torch.Tensor):
        out.append(str(st.dtype).replace('torch.', ''))
    elif isinstance(st, (tuple, list)):
        for s in st:
            out += state_dtypes(s, depth + 1)
    return out


print()
print('=== 5. 两段 384 的续块前向（状态传递），E 对 D ===')
hh = {}
for k in ('D chain', 'E D+fla-bf16'):
    set_cfg(k)
    with torch.no_grad(), AC:
        h1, st = m._hidden(X, None, 0)
        h2, st2 = m._hidden(batch[:, 384:768], st, 384)
        torch.cuda.synchronize()
        hh[k] = (h1.float(), h2.float(), st2)
dt = sorted(set(state_dtypes(hh['E D+fla-bf16'][2])))
for i, lab in ((0, '第一段隐藏态'), (1, '第二段隐藏态（经由第一段的状态）')):
    a, b = hh['D chain'][i], hh['E D+fla-bf16'][i]
    print('   %s：|Δ| 均值 %.3e（std 的 %.3f%%）最大 %.3e' % (lab, (a - b).abs().mean().item(),
                                                  (a - b).abs().mean().item() / a.std().item() * 100, (a - b).abs().max().item()))
print('   E 携带状态里的类型：%s' % dt)
del hh, h1, h2, st, st2
set_cfg('D chain')

# ----------------------------------------------------------------------------------------------
# 6. 300 步配对训练
# ----------------------------------------------------------------------------------------------
sd0 = {k: v.detach().clone() for k, v in m.state_dict().items()}
batches = []
for i in range(300):
    s0 = 50000 + i * 32 * 500
    w_ = torch.stack([stream[s:s + 385] for s in range(s0, s0 + 32 * 500, 500)]).to(DEV)
    batches.append((w_[:, :-1].contiguous(), w_[:, 1:].contiguous()))
log('300 个批次就绪')


def train300(name):
    m.load_state_dict(sd0)
    o_ = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    set_cfg(name)
    losses = []
    for Xb, Yb in batches:
        o_.zero_grad(set_to_none=True)
        with AC:
            loss, _ = m.forward_loss(Xb, Yb, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o_.step()
        losses.append(loss.item())
    del o_
    return losses


print()
print('=== 6. 300 步配对训练（同一份初始权重，每步同一批数据，lr 3e-4 恒定）===')
L = {k: train300(k) for k in ('D chain', 'F E+ce-gemm')}
for k, v in L.items():
    print('   %-13s loss @1 %.4f | @100 %.4f | @200 %.4f | @300 %.4f | 末 100 步均值 %.5f' % (
        k, v[0], v[99], v[199], v[299], statistics.mean(v[200:])))
d = [a - b for a, b in zip(L['D chain'], L['F E+ce-gemm'])]
print('   F − D：末 100 步 |Δ| 均值 %.4f，带符号均值 %+.5f；逐步 |Δ| 的中位数 %.4f、最大 %.4f' % (
    statistics.mean(abs(x) for x in d[200:]), statistics.mean(d[200:]), statistics.median(abs(x) for x in d), max(abs(x) for x in d)))
print('峰值显存 %.2f GB | 总耗时 %.0fs' % (torch.cuda.max_memory_allocated() / 1e9, time.time() - T0))
print('BF16 SPEED TEST DONE')
