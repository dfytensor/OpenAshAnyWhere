# -*- coding: utf-8 -*-
"""test_fla_pack.py — FLA 输入打包的融合内核（fla_pack.py，v5.4-FP）对 eager 参考实现的数值对照 + 耗时（GPU 空闲时约 1 分钟）
   默认跑小形状（含移位 / 不移位、有无携带的前一键、有无学习扩展）与训练的真实形状；每项检查：
     前向   q / k / v / g / beta 对参考实现：最大相对差、逐位相同占比
     反向   全部 7 个可微输入（qq、c_tok、kx、log_a、β_h、w、b）的梯度相对 L2 偏差
     确定性 融合路径重复两次，前向与梯度逐位相同
   --time 时另测真实形状的耗时（eager 对 融合，前向 与 前向+反向）。
   通过线：前向最大相对差 ≤ 1e-5（全程 fp32，只有求和顺序不同）；
          梯度相对 L2 偏差 ≤ 1e-4（qq / kx 的梯度经 bf16 舍入，≤ 1e-2）。
"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import fla_pack as FP

assert FP.TRITON_OK, 'Triton unavailable'
DEV = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True            # 与 train_ab.py 一致（参考实现里 β 门的 einsum 走 TF32）
TIME = '--time' in sys.argv
BF16, F32 = torch.bfloat16, torch.float32
NAMES = ('qq', 'c_tok', 'kx', 'log_a', 'beta_h', 'w', 'b')


def tol(name, cdt):
    """梯度相对 L2 偏差的通过线：经 bf16 舍入的梯度（qq、kx，以及 c_tok 为 bf16 时）≤ 1e-2，其余 ≤ 1e-4"""
    if name in ('qq', 'kx') or (name == 'c_tok' and cdt == BF16):
        return 1e-2
    return 1e-4


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def maxrel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).abs() / b.abs().clamp_min(1e-3)).max().item(), (a == b).float().mean().item()


def make(B, H, S, dh, D, mh, shift, has_kprev, cdt=BF16):
    torch.manual_seed(0)
    qq = (torch.randn(B, S, H, D, device=DEV) * 0.5).to(BF16).permute(0, 2, 1, 3)               # 线性层输出的置换视图
    c_tok = ((torch.randn(B, S, dh, H, device=DEV) * 0.7).to(cdt).permute(0, 2, 1, 3) * 0.8).detach()  # dmk 里是 Linear 的 bf16 输出
    kx = (torch.randn(B, S, H, D - dh, device=DEV) * 0.5).to(BF16).permute(0, 2, 1, 3) if D > dh else None
    la = torch.randn(H, S, device=DEV) * 0.3 - 1.0
    log_a = la.view(1, H, S).expand(B, H, S).detach()                                        # 与模型同样的展开视图（批维步长 0）
    beta_h = torch.rand(H, device=DEV) + 0.5
    w = torch.randn(H, D, device=DEV) * 0.02
    b = torch.randn(H, device=DEV) * 0.1
    kprev0 = torch.randn(B, mh, D, device=DEV) if (has_kprev and mh > 0) else None
    g = {'gq': torch.randn(B, S, H, D, device=DEV), 'gk': torch.randn(B, S, H, D, device=DEV),
         'gv': torch.randn(B, S, H, D, device=DEV), 'gg': torch.randn(B, S, H, device=DEV),
         'gb': torch.randn(B, S, H, device=DEV)}
    return [qq, c_tok, kx, log_a, beta_h, w, b], kprev0, g


def leaves(vals):
    out = []
    for v in vals:
        if v is None:
            out.append(None)
        elif v.dim() == 3 and v.stride(0) == 0:                 # 展开的 log_a：保留步长（含 0），直接做成叶子
            out.append(v.detach().requires_grad_(True))
        else:
            out.append(v.detach().clone().requires_grad_(True))
    return out


def run(fn, vals, kprev0, mh, shift, g):
    outs = fn(*vals, kprev0, mh, shift)[:5]
    q, k, v, gg, bb = outs
    total = (q * g['gq']).sum() + (k * g['gk']).sum() + (v * g['gv']).sum() + (gg * g['gg']).sum() + (bb * g['gb']).sum()
    total.backward()
    return outs, [None if x is None else (None if x.grad is None else x.grad.clone()) for x in vals]


ok = True
cases = [(2, 4, 7, 3, 5, 1, True, False, F32), (2, 4, 7, 3, 5, 1, True, True, F32), (2, 4, 7, 3, 5, 1, False, False, F32),
         (2, 4, 7, 3, 3, 1, True, False, F32), (2, 4, 7, 3, 5, 1, True, True, BF16), (2, 4, 7, 3, 5, 1, False, False, BF16),
         (3, 8, 5, 96, 240, 3, True, True, BF16), (32, 8, 384, 96, 240, 3, True, False, BF16),
         (32, 8, 384, 96, 240, 3, True, False, F32)]
for case in cases:
    vals, kprev0, g = make(*case)
    mh, shift, cdt = case[5], case[6], case[8]
    ref_outs, gr = run(FP.fla_pack_ref, leaves(vals), kprev0, mh, shift, g)
    outs_f, gf = run(FP.fla_pack, leaves(vals), kprev0, mh, shift, g)
    fwd = [maxrel(a, b) for a, b in zip(outs_f, ref_outs)]
    pairs = [(n_, a, b) for n_, a, b in zip(NAMES, gf, gr) if a is not None and b is not None]
    f_ok = all(m <= 1e-5 for m, _ in fwd)
    g_ok = all(rel(a, b) <= tol(n_, cdt) for n_, a, b in pairs)
    outs1, g1 = run(FP.fla_pack, leaves(vals), kprev0, mh, shift, g)
    outs2, g2 = run(FP.fla_pack, leaves(vals), kprev0, mh, shift, g)
    det = all(torch.equal(a, b) for a, b in zip(outs1, outs2))
    det &= all((a is None and b is None) or (a is not None and torch.equal(a, b)) for a, b in zip(g1, g2))
    good = f_ok and g_ok and det
    ok &= good
    print('[B%d H%d S%d dh%d D%d mh%d shift%d kprev%d] c=%s' % (case[:8] + (str(cdt).split('.')[-1],)))
    print('   fwd max rel: ' + ' '.join('%.1e' % m for m, _ in fwd) + ' | bitwise: ' + ' '.join('%.3f' % f for _, f in fwd)
          + ' -> %s' % ('OK' if f_ok else 'MISMATCH'))
    print('   grad rel L2: ' + ' '.join('%s %.1e' % (n_, rel(a, b)) for n_, a, b in pairs) + ' -> %s' % ('OK' if g_ok else 'MISMATCH'))
    print('   determinism: %s | -> %s' % ('bitwise identical' if det else 'DIFFERS', 'PASS' if good else 'FAIL'))
print('FLA PACK TEST', 'PASS' if ok else 'FAIL')
if not TIME:
    sys.exit(0 if ok else 1)

vals, kprev0, g = make(32, 8, 384, 96, 240, 3, True, False, BF16)
MH, SH = 3, True


def timed(fn, with_bwd, n=20):
    def one():
        lv = leaves(vals)
        if with_bwd:
            run(fn, lv, kprev0, MH, SH, g)
        else:
            fn(*lv, kprev0, MH, SH)
    for _ in range(4):
        one()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        one()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


tf_ref, tf_new = timed(FP.fla_pack_ref, False), timed(FP.fla_pack, False)
tfb_ref, tfb_new = timed(FP.fla_pack_ref, True), timed(FP.fla_pack, True)
print('real shapes, per layer: forward ref %.3f ms -> fused %.3f ms (%+.3f) | fwd+bwd ref %.3f ms -> fused %.3f ms (%+.3f) | x7 layers per step: %+.1f ms' % (
    tf_ref, tf_new, tf_new - tf_ref, tfb_ref, tfb_new, tfb_new - tfb_ref, 7 * (tfb_new - tfb_ref)))
