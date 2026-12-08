# -*- coding: utf-8 -*-
"""fused_hot_ops.py — v5.6-TF2：第三批融合（默认关闭，OPENASH_TRITON_FUSE2=1 时启用；设计上与前四个加速开关同时开）。

依据（2026-12-07 热点表，profile_hot_ops.out，四个开关全开，bs32×384）：一步约 270 ms 里逐元素胶水前向约 40 ms、
反向约 75 ms。最大的两串都在主记忆的读出路径上：

  1. read_mix(o, aux, mix)                 「aux 读出 + 逐头混合」
       m = mix_h · o + (1 − mix_h) · aux   （aux = einsum(o, o_read)，仍由 bf16 bmm 算；m 直接出 bf16，供下一个 bmm 用）
     原路径：o 先转 fp32，再被 autocast 转回 bf16 去做 bmm，然后 mul、mul、add，再被 autocast 转回 bf16；
     反向是两次广播乘、两次逐元素乘、两次求和、两次 add_、几次类型转换。
     前向：m 的 fp32 值与 eager 完全相同（bf16→fp32→bf16 无损；fp32 乘加只差末位），输出就是它舍入到 bf16。
     反向（一个 kernel）：go = mix·gm（bf16，直接交给 FLA 的反向）；gaux = (1−mix)·gm（bf16，直接交给 bmm 的反向）；
                          gmix = Σ_d gm·(o − aux)（逐行写出再求和，不用原子加）。

  2. gated_rms_out(o, gate, acc)           KV 通道的输出级 _kv_out（v4.3 GDN 式：逐 token RMS（heads 维）+ 逐通道门），可顺带加上 out_l
       r = bf16(rsqrt(mean_h(o²) + eps))；y = acc + bf16( bf16(gate·o) · r )
     eager 的中间量按 bf16 舍入（r、gate、gate·o、乘积），这里逐步复刻，所以前向与 eager 逐位相同；
     输出直接写成 (B, d_head, S, heads) 布局，省掉一次转置拷贝。
     反向（一个 kernel，解析式，fp32）：gt = gy·r；go = gate·gt + o·(2/H)·dms，dms = (Σ_h gy·t)·(−½)·ru³；gg = Σ gy·o·r。

  3. shared_cast(x, n, dtype)
     autocast 下每个 Linear 都把同一个 fp32 输入各转一次 bf16（一层里 8 次），反向再各转回来并用 add_ 累加。
     这里只转一次、返回 n 个共享存储的视图；反向把 n 个梯度按 fp32 相加再转回 x 的类型。
     前向逐位不变（同一个舍入）；反向只差 fp32 加法的顺序。

  4. lse_gather(logits, targets) / softmax_minus_onehot(logits, targets, dtype)
     交叉熵的逐行归约。eager 的前向对整块 logits（块 × 词表的 fp32）依次做 amax、减、exp、求和、取目标，反向再做 softmax、
     scatter_add、舍入，每个 kernel 都把整块读一遍；这里前向一个 kernel（在线 max/sum）、反向一个 kernel（两遍）。
     与 torch 只差求和顺序（fp32 末位）；目标 logit 逐位相同。

CPU / 无 Triton / 非 CUDA 张量一律回退到参考实现。参考实现在文件开头，test_fused_hot_ops.py 以它们为对照。
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

TRITON_OK = _HAS_TRITON and torch.cuda.is_available()


# ---------------------------------------------------------------- 参考实现
def read_mix_ref(o, aux, mix):
    """eager 路径（o 先转 fp32）：mix.view(1,1,-1,1) * o + (1 - mix.view(1,1,-1,1)) * aux，再被 autocast 转回 o 的类型。"""
    mx = mix.view(1, 1, -1, 1)
    return (mx * o.float() + (1 - mx) * aux).to(o.dtype)


def gated_rms_out_ref(o, gate, acc, eps=1e-6, o2=None):
    """o (B,S,H,D) → _kv_out：逐字对应 open_ash_v3.py 的 _kv_out（kv_out_gdn 分支）与随后的 out_l + ...，布局 (B,D,S,H)。
    o2 给出时先做 o_p + o2.permute(...)（主记忆读出 + 侧记忆读出），同 dmk 的 dm_state 分支。"""
    o_p = o.permute(0, 3, 1, 2)
    if o2 is not None:
        o_p = o_p + o2.permute(0, 3, 1, 2).to(o_p.dtype)
    rms = o_p.float().pow(2).mean(dim=3, keepdim=True).add_(eps).rsqrt().to(o_p.dtype)
    y = gate.view(1, -1, 1, 1).to(o_p.dtype) * o_p * rms
    return y if acc is None else acc + y


def shared_cast_ref(x, n, dtype):
    return tuple(x.to(dtype) for _ in range(n))


def _pow2(n):
    p = 16
    while p < n:
        p *= 2
    return p


if _HAS_TRITON:
    @triton.jit
    def _mix_fwd_kernel(O, A, MIX, Y, M, N, H, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        h = row % H
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        o = tl.load(O + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(A + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        mx = tl.load(MIX + h).to(tl.float32)
        tl.store(Y + row * N + offs, (mx * o + (1.0 - mx) * a).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _mix_bwd_kernel(O, A, MIX, GY, GO, GA, GS, M, N, H, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        for i in range(ROWS):
            ridx = pid * ROWS + i
            row = ridx.to(tl.int64)
            rmask = mask & (ridx < M)
            o = tl.load(O + row * N + offs, mask=rmask, other=0.0).to(tl.float32)
            a = tl.load(A + row * N + offs, mask=rmask, other=0.0).to(tl.float32)
            h = ridx % H
            mx = tl.load(MIX + h, mask=ridx < M, other=0.0).to(tl.float32)
            gy = tl.load(GY + row * N + offs, mask=rmask, other=0.0).to(tl.float32)
            tl.store(GO + row * N + offs, (mx * gy).to(GO.dtype.element_ty), mask=rmask)
            tl.store(GA + row * N + offs, ((1.0 - mx) * gy).to(GA.dtype.element_ty), mask=rmask)
            tl.store(GS + ridx, tl.sum(gy * (o - a), axis=0), mask=ridx < M)

    @triton.jit
    def _gated_rms_fwd_kernel(O, O2, G, ACC, Y, S, D, H, eps,
                              HAS_O2: tl.constexpr, HAS_ACC: tl.constexpr, ROUND: tl.constexpr,
                              BLOCK_D: tl.constexpr, BLOCK_H: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)                      # b·S + s
        s = tok % S
        b = tok // S
        offs_d = tl.arange(0, BLOCK_D)
        offs_h = tl.arange(0, BLOCK_H)
        md = offs_d < D
        mh = offs_h < H
        o = tl.load(O + tok * (H * D) + offs_h[:, None] * D + offs_d[None, :],
                    mask=md[None, :] & mh[:, None], other=0.0).to(tl.float32)      # (H, D)
        if HAS_O2:
            o2 = tl.load(O2 + tok * (H * D) + offs_h[:, None] * D + offs_d[None, :],
                         mask=md[None, :] & mh[:, None], other=0.0).to(tl.float32)
            o = o + o2
            if ROUND:
                o = o.to(tl.bfloat16).to(tl.float32)             # 参考：o_p + d_out.permute(...) 在 bf16 下相加
        ms = tl.sum(o * o, axis=0) / H
        r = tl.rsqrt(ms + eps)
        g = tl.load(G + offs_d, mask=md, other=0.0).to(tl.float32)
        if ROUND:
            r = r.to(tl.bfloat16).to(tl.float32)
            g = g.to(tl.bfloat16).to(tl.float32)
        t = g[None, :] * o
        if ROUND:
            t = t.to(tl.bfloat16).to(tl.float32)
        y = t * r[None, :]
        if ROUND:
            y = y.to(tl.bfloat16).to(tl.float32)
        yt = tl.trans(y)                                          # (D, H)
        out_base = (b * D + offs_d[:, None]) * (S * H) + s * H + offs_h[None, :]
        m3 = md[:, None] & mh[None, :]
        if HAS_ACC:
            yt = tl.load(ACC + out_base, mask=m3, other=0.0).to(tl.float32) + yt
        tl.store(Y + out_base, yt.to(Y.dtype.element_ty), mask=m3)

    @triton.jit
    def _gated_rms_bwd_kernel(O, O2, G, GY, GO, GO2, GG, S, D, H, eps,
                              HAS_O2: tl.constexpr, ROUND: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_H: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)
        s = tok % S
        b = tok // S
        offs_d = tl.arange(0, BLOCK_D)
        offs_h = tl.arange(0, BLOCK_H)
        md = offs_d < D
        mh = offs_h < H
        m2 = md[None, :] & mh[:, None]
        m3 = md[:, None] & mh[None, :]
        o_off = tok * (H * D) + offs_h[:, None] * D + offs_d[None, :]
        o = tl.load(O + o_off, mask=m2, other=0.0).to(tl.float32)
        if HAS_O2:
            o = o + tl.load(O2 + o_off, mask=m2, other=0.0).to(tl.float32)
            if ROUND:
                o = o.to(tl.bfloat16).to(tl.float32)
        gy = tl.trans(tl.load(GY + (b * D + offs_d[:, None]) * (S * H) + s * H + offs_h[None, :], mask=m3, other=0.0).to(tl.float32))
        ms = tl.sum(o * o, axis=0) / H
        ru = tl.rsqrt(ms + eps)
        g = tl.load(G + offs_d, mask=md, other=0.0).to(tl.float32)
        if ROUND:
            r = ru.to(tl.bfloat16).to(tl.float32)
            gb = g.to(tl.bfloat16).to(tl.float32)
            t = (gb[None, :] * o).to(tl.bfloat16).to(tl.float32)
        else:
            r, gb, t = ru, g, g[None, :] * o
        go = gb[None, :] * (gy * r[None, :])
        dms = tl.sum(gy * t, axis=0) * (-0.5) * ru * ru * ru
        go = go + o * (2.0 / H) * dms[None, :]
        tl.store(GO + o_off, go.to(GO.dtype.element_ty), mask=m2)
        if HAS_O2:
            tl.store(GO2 + o_off, go.to(GO2.dtype.element_ty), mask=m2)
        tl.store(GG + tok * D + offs_d, tl.sum(gy * o * r[None, :], axis=0), mask=md)


class _MixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, aux, mix, heads):
        M, N = o.shape
        y = torch.empty((M, N), dtype=o.dtype, device=o.device)
        _mix_fwd_kernel[(M,)](o, aux, mix, y, M, N, heads, BLOCK=_pow2(N), num_warps=4)
        ctx.save_for_backward(o, aux, mix)
        ctx.heads = heads
        return y

    @staticmethod
    def backward(ctx, grad_out):
        o, aux, mix = ctx.saved_tensors
        M, N = o.shape
        gy = grad_out.contiguous()
        go, ga = torch.empty_like(o), torch.empty_like(aux)
        ROWS = 8 if N <= 256 else 4
        NB = (M + ROWS - 1) // ROWS
        gs = torch.empty((M,), dtype=torch.float32, device=o.device)
        _mix_bwd_kernel[(NB,)](o, aux, mix, gy, go, ga, gs, M, N, ctx.heads, ROWS=ROWS, BLOCK=_pow2(N), num_warps=4)
        return go, ga, gs.view(-1, ctx.heads).sum(0), None


class _GatedRmsOutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, gate, acc, o2, eps):
        B, S, H, D = o.shape
        y = torch.empty((B, D, S, H), dtype=(acc.dtype if acc is not None else o.dtype), device=o.device)
        _gated_rms_fwd_kernel[(B * S,)](o, o2 if o2 is not None else o, gate, acc if acc is not None else o, y, S, D, H, eps,
                                        HAS_O2=(o2 is not None), HAS_ACC=(acc is not None), ROUND=(o.dtype == torch.bfloat16),
                                        BLOCK_D=_pow2(D), BLOCK_H=_pow2(H), num_warps=4)
        ctx.save_for_backward(o, o2, gate)
        ctx.eps = eps
        ctx.acc_used = acc is not None
        return y

    @staticmethod
    def backward(ctx, grad_out):
        o, o2, gate = ctx.saved_tensors
        B, S, H, D = o.shape
        gy = grad_out.contiguous()
        go = torch.empty_like(o)
        go2 = torch.empty_like(o2) if o2 is not None else go
        gg = torch.empty((B * S, D), dtype=torch.float32, device=o.device)
        _gated_rms_bwd_kernel[(B * S,)](o, o2 if o2 is not None else o, gate, gy, go, go2, gg, S, D, H, ctx.eps,
                                        HAS_O2=(o2 is not None), ROUND=(o.dtype == torch.bfloat16),
                                        BLOCK_D=_pow2(D), BLOCK_H=_pow2(H), num_warps=4)
        return go, gg.sum(0), (gy if ctx.acc_used else None), (go2 if o2 is not None else None), None


class _SharedCastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n, dtype):
        ctx.x_dtype = x.dtype
        xb = x.to(dtype)
        st = xb.unsqueeze(0).expand(n, *xb.shape)            # n 个共享同一块存储的视图
        return tuple(v for v in st)

    @staticmethod
    def backward(ctx, *grads):
        g = grads[0].float()
        for gi in grads[1:]:
            g = g + gi.float()
        return g.to(ctx.x_dtype), None, None


# ---- 交叉熵的逐行归约（v5.6-TF2）--------------------------------------------------------------------------
# 前向：logsumexp + 目标 logit；反向：softmax − onehot + 舍入。eager 各是 5–7 个对整块 logits 的逐元素 / 归约 kernel
# （每遍都要把 (块 × 词表) 的 fp32 读一遍），这里各融成对每行扫一遍（或两遍）的 kernel。求和顺序与 torch 不同，差 fp32 末位。
if _HAS_TRITON:
    @triton.jit
    def _lse_gather_kernel(X, T, LSE, TGT, V, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        t = tl.load(T + row).to(tl.int64)
        m = float('-inf')
        s = 0.0
        tgt = 0.0
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            # v5.6-TF4a：X 可以是 fp32，也可以是 bf16（bf16 → fp32 的读入是精确的，两种输入下结果逐位相同）
            x = tl.load(X + row * V + offs, mask=offs < V, other=float('-inf')).to(tl.float32)
            mn = tl.maximum(m, tl.max(x, axis=0))
            s = s * tl.exp(m - mn) + tl.sum(tl.exp(x - mn), axis=0)
            m = mn
            tv = tl.sum(tl.where(offs == t, x, 0.0), axis=0)
            tgt = tl.where((t >= start) & (t < start + BLOCK), tv, tgt)
        tl.store(LSE + row, m + tl.log(s))
        tl.store(TGT + row, tgt)

    @triton.jit
    def _softmax_onehot_kernel(X, T, P, V, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        t = tl.load(T + row).to(tl.int64)
        m = float('-inf')
        s = 0.0
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(X + row * V + offs, mask=offs < V, other=float('-inf')).to(tl.float32)
            mn = tl.maximum(m, tl.max(x, axis=0))
            s = s * tl.exp(m - mn) + tl.sum(tl.exp(x - mn), axis=0)
            m = mn
        lse = m + tl.log(s)
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < V
            x = tl.load(X + row * V + offs, mask=mask, other=float('-inf')).to(tl.float32)
            p = tl.exp(x - lse)
            p = tl.where(offs == t, p - 1.0, p)
            tl.store(P + row * V + offs, p.to(P.dtype.element_ty), mask=mask)


def lse_gather(logits, targets):
    """logits (M, V) fp32 或 bf16（v5.6-TF4a），连续；targets (M,)。返回 (logsumexp (M,), 目标 logit (M,))，都是 fp32。"""
    M, V = logits.shape
    if not (TRITON_OK and logits.is_cuda and logits.dtype in (torch.float32, torch.bfloat16) and logits.is_contiguous()
            and targets.is_contiguous() and targets.device == logits.device):
        logits = logits.float()
        return torch.logsumexp(logits, dim=-1), logits.gather(1, targets[:, None]).squeeze(1).float()
    lse, tgt = torch.empty(M, dtype=torch.float32, device=logits.device), torch.empty(M, dtype=torch.float32, device=logits.device)
    _lse_gather_kernel[(M,)](logits, targets, lse, tgt, V, BLOCK=1024, num_warps=4)
    return lse, tgt


def softmax_minus_onehot(logits, targets, dtype=torch.bfloat16):
    """softmax(logits) − onehot(targets)，按 dtype 舍入后返回 (M, V)。logits 可以是 fp32 或 bf16（v5.6-TF4a）。"""
    M, V = logits.shape
    if not (TRITON_OK and logits.is_cuda and logits.dtype in (torch.float32, torch.bfloat16) and logits.is_contiguous()
            and targets.is_contiguous() and targets.device == logits.device and dtype in (torch.bfloat16, torch.float32)):
        logits = logits.float()
        p = torch.softmax(logits, dim=-1)
        p.scatter_add_(1, targets[:, None], p.new_full((M, 1), -1.0))
        return p.to(dtype)
    p = torch.empty((M, V), dtype=dtype, device=logits.device)
    _softmax_onehot_kernel[(M,)](logits, targets, p, V, BLOCK=1024, num_warps=4)
    return p


def _usable(*ts):
    return TRITON_OK and all(t.is_cuda and t.dtype in (torch.bfloat16, torch.float32) for t in ts)


def _rows(t):
    return t.contiguous().view(-1, t.shape[-1])


def read_mix(o, aux, mix):
    """训练 / 整段路径上的主记忆 aux 读出混合。o、aux (B,S,H,N)；mix (H,) fp32。输出与 o 同 dtype。"""
    heads = o.shape[2]
    if not (_usable(o, aux, mix) and aux.shape == o.shape and aux.dtype == o.dtype and mix.dtype == torch.float32):
        return read_mix_ref(o, aux, mix)
    # FLA 的输出与 einsum 的输出都可能是转置视图：各拷贝一次（eager 路径里这里本来就有两次同样大小的类型转换）
    o, aux, mix = o.contiguous(), aux.contiguous(), mix.contiguous()
    return _MixFn.apply(_rows(o), _rows(aux), mix, heads).view(o.shape)


def gated_rms_out(o, gate, acc=None, eps=1e-6, o2=None):
    """_kv_out（kv_out_gdn 分支）：o (B,S,H,D) 连续；gate (D,) fp32；acc (B,D,S,H) 连续或 None；o2 形状同 o 或 None。输出 (B,D,S,H)。"""
    B, S, H, D = o.shape
    if not o.is_contiguous():
        o = o.contiguous()                                        # einsum 的输出可能是转置视图；拷贝一次仍远比 eager 链便宜
    ok2 = o2 is None or (o2.shape == o.shape and o2.dtype == o.dtype and o2.is_contiguous())
    if not (_usable(o, gate) and o.is_contiguous() and gate.dtype == torch.float32 and gate.is_contiguous() and ok2
            and (acc is None or (acc.is_contiguous() and acc.shape == (B, D, S, H)
                                 and acc.dtype in (torch.bfloat16, torch.float32)))):
        return gated_rms_out_ref(o, gate, acc, eps, o2)
    return _GatedRmsOutFn.apply(o, gate.contiguous(), acc, o2, eps)


def shared_cast(x, n, dtype):
    """把 x 转成 dtype 一次，返回 n 个共享存储的视图（前向与各转一次逐位相同；反向按 fp32 求和）。"""
    if not (_usable(x) and x.numel() > 0 and x.dtype != dtype):
        return shared_cast_ref(x, n, dtype)
    return _SharedCastFn.apply(x, n, dtype)
