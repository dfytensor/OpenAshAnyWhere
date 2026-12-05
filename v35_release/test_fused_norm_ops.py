# -*- coding: utf-8 -*-
"""test_fused_norm_ops.py — fused_norm_ops.py（v5.3-TF）对 eager 参考实现的数值对照 + 耗时（GPU）
   默认小形状（显存 < 1 GB）；--full 用训练的真实形状（bs32×384）并计时（GPU 空闲时跑，约 20 秒）。
   每条链检查：
     前向   逐位相同元素占比、最大绝对差、最大相对差
     反向   每个输入 / 权重的梯度：相对 L2 偏差 ||Δg||/||g||、逐位相同占比
     确定性 融合路径重复两次反向，梯度逐位相同
   通过线：前向最大相对误差——参考实现里有 bf16 中间舍入的链 ≤ 一个 bf16 末位（2^-7），全程 fp32 的链 ≤ 1e-5
                    （fp32 输出因行内求和顺序不同必然有末位差，逐位相同占比只作参考，不作判据）；
          梯度相对 L2 偏差：参考链含 bf16 中间舍入的 ≤ 2e-2，全程 fp32 的 ≤ 1e-5。
"""
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import fused_norm_ops as FU

FULL = '--full' in sys.argv
DEV = 'cuda'
assert FU.TRITON_OK, 'Triton unavailable'
BF16, F32 = torch.bfloat16, torch.float32


def stats(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return (a == b).float().mean().item(), d.max().item(), (d / b.abs().clamp_min(1e-6)).max().item()


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def make(specs, seed):
    torch.manual_seed(seed)
    ts = []
    for (shape, dt, rg) in specs:
        t = (torch.randn(*shape, device=DEV) * 0.7)
        if len(shape) == 1:
            t = t.abs() + 0.5                       # 权重取正
        t = t.to(dt)
        if rg:
            t.requires_grad_(True)
        ts.append(t)
    return ts


def run_both(fn_ref, fn_fused, specs, gshape, label, tol, time_it):
    """specs: [(shape, dtype, requires_grad)]；gshape: 上游梯度的形状（fp32，除非链输出是 bf16）"""
    gdtype = BF16 if specs[0][1] == BF16 and fn_fused is FU.swiglu else F32
    res = {}
    for is_ref, fn in ((True, fn_ref), (False, fn_fused)):
        ts = make(specs, 2024)
        torch.manual_seed(123)
        g = torch.randn(*gshape, device=DEV).to(gdtype)
        y = fn(*ts)
        y.backward(g)
        res[is_ref] = (y.detach(), [None if t.grad is None else t.grad.clone() for t in ts])
    yr, gr = res[True]
    yf, gf = res[False]
    eq, mx, mr = stats(yf, yr)
    # 通过线看相对误差（fp32 输出因归约顺序不同必有末位差，逐位占比只作参考；bf16 输出 / 经 bf16 舍入的链 ≤ 一个 bf16 末位）
    fwd_ok = (mr <= tol[1]) and yf.dtype == yr.dtype
    names = ['x%d' % i if len(s[0]) > 1 else 'w' for i, s in enumerate(specs)]
    bwd_ok = True
    print('  [%s] fwd: max rel %.2e (tol %.0e) | bitwise %.4f%% | max|Δ| %.2e | dtype %s %s' % (
        label, mr, tol[1], eq * 100, mx, str(yf.dtype).split('.')[-1], 'OK' if fwd_ok else 'MISMATCH'))
    for n, a, b in zip(names, gf, gr):
        if b is None:
            continue
        r = rel(a, b)
        good = r <= tol[0]
        bwd_ok &= good
        print('      grad %-3s rel L2 %.2e  bitwise %.4f%%  (tol %.0e) %s' % (
            n, r, (a == b).float().mean().item() * 100, tol[0], 'OK' if good else 'MISMATCH'))
    ts = make(specs, 2024)
    torch.manual_seed(123)
    g = torch.randn(*gshape, device=DEV).to(gdtype)
    gg = []
    for _ in range(2):
        for t in ts:
            t.grad = None
        fn_fused(*ts).backward(g)
        gg.append([None if t.grad is None else t.grad.clone() for t in ts])
    det = all((a is None and b is None) or (a is not None and torch.equal(a, b)) for a, b in zip(gg[0], gg[1]))
    line = '      determinism (two fused backwards): %s' % ('bitwise identical' if det else 'DIFFERS')
    tref = tfus = float('nan')
    if time_it:
        def one(fn):
            ts = make(specs, 7)
            torch.manual_seed(123)
            g = torch.randn(*gshape, device=DEV).to(gdtype)

            def step():
                for t in ts:
                    t.grad = None
                fn(*ts).backward(g)
            for _ in range(4):
                step()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(20):
                step()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / 20
        tref, tfus = one(fn_ref), one(fn_fused)
        line += ' | fwd+bwd: ref %.3f ms -> fused %.3f ms (%+.3f)' % (tref, tfus, tfus - tref)
    print(line)
    good_all = fwd_ok and bwd_ok and det
    print('      -> %s' % ('PASS' if good_all else 'FAIL'))
    return good_all, tref, tfus


def suite(B, S, time_it):
    ok = True
    saved = []
    for N in (768, 240):
        for dt in (BF16, F32):
            r = run_both(FU.rms_norm_ref, FU.rms_norm, [((B, S, N), dt, True), ((N,), F32, True)], (B, S, N),
                         'rms_norm N=%d x=%s' % (N, str(dt).split('.')[-1]),
                         (2e-2, 2 ** -7) if dt == BF16 else (1e-5, 1e-5), time_it)
            ok &= r[0]
            saved.append(('rms_norm N=%d %s' % (N, str(dt).split('.')[-1]), r[1], r[2]))
    H, D, E = 8, 240, 896
    for pdt in (BF16, F32):
        r = run_both(FU.rms_out_gate_ref, FU.rms_out_gate,
                     [((B, S, H, D), F32, True), ((B, S, H, D), pdt, True), ((D,), F32, True)], (B, S, H, D),
                     'rms_out_gate pre=%s' % str(pdt).split('.')[-1],
                     (2e-2, 2 ** -7) if pdt == BF16 else (1e-5, 1e-5), time_it)
        ok &= r[0]
        saved.append(('rms_out_gate pre=%s' % str(pdt).split('.')[-1], r[1], r[2]))
    for dt in (BF16, F32):
        r = run_both(FU.swiglu_ref, FU.swiglu, [((B, S, E), dt, True), ((B, S, E), dt, True)], (B, S, E),
                     'swiglu %s' % str(dt).split('.')[-1],
                     (2e-2, 2 ** -7) if dt == BF16 else (1e-5, 1e-5), time_it)
        ok &= r[0]
        saved.append(('swiglu %s' % str(dt).split('.')[-1], r[1], r[2]))
    if time_it:
        print()
        print('  === timing summary (fwd+bwd per call) ===')
        for name, a, b in saved:
            print('  %-28s ref %7.3f ms | fused %7.3f ms | %+.3f' % (name, a, b, b - a))
    return ok


t0 = time.time()
ok = suite(32, 384, True) if FULL else suite(3, 17, False)
print('FUSED NORM OPS TEST (%s): %s  [%.0fs]' % ('full' if FULL else 'small', 'PASS' if ok else 'FAIL', time.time() - t0))
sys.exit(0 if ok else 1)
