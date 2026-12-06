# -*- coding: utf-8 -*-
"""test_fused_hot_ops.py — fused_hot_ops.py 的三个算子对参考实现（小形状，GPU 空闲时约 40 秒）。
   1. read_mix：前向与参考比较逐位相同率；梯度对参考的 autograd 比较相对 L2
   2. gated_rms_out：前向与 eager（含 bf16 中间舍入）逐位相同率；梯度相对 L2
   3. shared_cast：前向逐位相同；梯度与「各转一次」的 autograd 比较
"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import fused_hot_ops as FH                                        # noqa: E402

assert FH.TRITON_OK, 'needs CUDA + Triton'
DEV = 'cuda'
torch.manual_seed(0)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


allok = True
print('=== 1. read_mix ===')
for (B, S, H, N) in ((2, 5, 4, 96), (3, 7, 8, 240), (1, 1, 8, 240), (2, 17, 3, 130)):
    o = torch.randn(B, S, H, N, device=DEV).to(torch.bfloat16).requires_grad_()
    aux = torch.randn(B, S, H, N, device=DEV).to(torch.bfloat16).requires_grad_()
    o_mix = (torch.randn(H, device=DEV) * 2.0).requires_grad_()

    def ref():
        return FH.read_mix_ref(o, aux, torch.sigmoid(o_mix))

    def fus():
        return FH.read_mix(o, aux, torch.sigmoid(o_mix))

    yr, yf = ref(), fus()
    assert yr.dtype == yf.dtype == o.dtype and yr.shape == yf.shape
    eq = (yr == yf).float().mean().item()
    g = torch.randn_like(yf)
    gr = torch.autograd.grad(ref(), [o, aux, o_mix], g)
    gf = torch.autograd.grad(fus(), [o, aux, o_mix], g)
    gf2 = torch.autograd.grad(fus(), [o, aux, o_mix], g)
    r = [rel(a.float(), b.float()) for a, b in zip(gf, gr)]
    det = all(torch.equal(a, b) for a, b in zip(gf, gf2))
    ok = eq > 0.999 and r[2] < 1e-5 and det and gf[2].shape == (H,)
    allok &= ok
    print('  B%d S%d H%d N%d | 前向逐位相同 %.4f%% | 梯度相对 L2：o %.1e aux %.1e o_mix %.1e | 重复反向逐位相同 %s | %s' % (
        B, S, H, N, eq * 100, r[0], r[1], r[2], det, 'PASS' if ok else 'FAIL'))

print('=== 2. gated_rms_out ===')
for (B, S, H, D, acc_dt, use_o2) in ((2, 5, 8, 96, torch.float32, False), (3, 7, 8, 96, torch.float32, True),
                                     (2, 9, 4, 96, torch.bfloat16, True), (1, 3, 8, 96, None, True), (2, 5, 8, 130, torch.float32, False)):
    o = torch.randn(B, S, H, D, device=DEV).to(torch.bfloat16).requires_grad_()
    gate = (torch.ones(D, device=DEV) + 0.1 * torch.randn(D, device=DEV)).requires_grad_()
    acc = torch.randn(B, D, S, H, device=DEV).to(acc_dt).requires_grad_() if acc_dt is not None else None
    o2 = torch.randn(B, S, H, D, device=DEV).to(torch.bfloat16).requires_grad_() if use_o2 else None

    def ref():
        return FH.gated_rms_out_ref(o, gate, acc, 1e-6, o2)

    def fus():
        return FH.gated_rms_out(o, gate, acc, 1e-6, o2)

    yr, yf = ref(), fus()
    assert yr.dtype == yf.dtype and yr.shape == yf.shape == (B, D, S, H), (yr.shape, yf.shape, yr.dtype, yf.dtype)
    eq = (yr == yf).float().mean().item()
    mx = (yr.float() - yf.float()).abs().max().item()
    g = torch.randn_like(yf)
    ins = [o, gate] + ([acc] if acc is not None else []) + ([o2] if o2 is not None else [])
    gr = torch.autograd.grad(ref(), ins, g)
    gf = torch.autograd.grad(fus(), ins, g)
    gf2 = torch.autograd.grad(fus(), ins, g)
    r = [rel(a.float(), b.float()) for a, b in zip(gf, gr)]
    det = all(torch.equal(a, b) for a, b in zip(gf, gf2))
    ok = eq > 0.999 and max(r) < 4e-2 and det
    allok &= ok
    print('  B%d S%d H%d D%d acc=%s o2=%s | 前向逐位相同 %.4f%%（最大差 %.1e）| 梯度相对 L2 %s | 确定性 %s | %s' % (
        B, S, H, D, str(acc_dt).replace('torch.', '') if acc_dt else 'None', use_o2, eq * 100, mx,
        ' '.join('%.1e' % x for x in r), det, 'PASS' if ok else 'FAIL'))

print('=== 3. shared_cast ===')
for (M, K, N, n) in ((300, 768, 64, 8), (1024, 192, 2304, 3)):
    x = torch.randn(M, K, device=DEV).requires_grad_()
    Ws = [torch.randn(K, N, device=DEV).to(torch.bfloat16).requires_grad_() for _ in range(n)]

    def ref():
        return sum((x.to(torch.bfloat16) @ Wi).float().sum() for Wi in Ws)

    def fus():
        xs = FH.shared_cast(x, n, torch.bfloat16)
        assert len(xs) == n and all(xs[i].data_ptr() == xs[0].data_ptr() for i in range(1, n))
        return sum((xs[i] @ Wi).float().sum() for i, Wi in enumerate(Ws))

    yr, yf = ref(), fus()
    gr = torch.autograd.grad(ref(), [x] + Ws)
    gf = torch.autograd.grad(fus(), [x] + Ws)
    relx = rel(gf[0], gr[0])
    ok = torch.equal(yr, yf) and relx < 1e-6 and all(torch.equal(a, b) for a, b in zip(gf[1:], gr[1:]))
    allok &= ok
    print('  M%d K%d N%d ×%d | 前向逐位相同 %s | dx 相对差 %.1e | dW 逐位相同 %s | %s' % (
        M, K, N, n, torch.equal(yr, yf), relx, all(torch.equal(a, b) for a, b in zip(gf[1:], gr[1:])), 'PASS' if ok else 'FAIL'))
print('=== 4. lse_gather / softmax_minus_onehot ===')
for (M, V) in ((37, 501), (256, 1023), (64, 4096)):
    x = (torch.randn(M, V, device=DEV) * 4).float()
    t = torch.randint(0, V, (M,), device=DEV)
    lse_r = torch.logsumexp(x, -1)
    tgt_r = x.gather(1, t[:, None]).squeeze(1)
    lse_f, tgt_f = FH.lse_gather(x, t)
    p_r = torch.softmax(x, -1)
    p_r.scatter_add_(1, t[:, None], p_r.new_full((M, 1), -1.0))
    p_r = p_r.to(torch.bfloat16)
    p_f = FH.softmax_minus_onehot(x, t, torch.bfloat16)
    e1 = ((lse_f - lse_r).abs().max() / lse_r.abs().max()).item()
    e2 = (tgt_f - tgt_r).abs().max().item()
    e3 = rel(p_f.float(), p_r.float())
    eqp = (p_f == p_r).float().mean().item()
    ok = e1 < 1e-6 and e2 == 0.0 and e3 < 1e-2 and eqp > 0.999
    allok &= ok
    print('  M%d V%d | lse 相对最大差 %.1e | 目标 logit 逐位相同 %s | p−onehot 逐位相同 %.3f%%、相对 L2 %.1e | %s' % (
        M, V, e1, bool(e2 == 0.0), eqp * 100, e3, 'PASS' if ok else 'FAIL'))
print('FUSED HOT OPS TEST %s' % ('PASS' if allok else 'FAIL'))
