# -*- coding: utf-8 -*-
"""fused_glue_ops.py — v5.6-TF5（2026-12-08，OPENASH_TRITON_FUSE5）：精简版训练步里两处逐元素胶水的前向 / 反向内核。

剖析（profile_dy.out）里 dy 每步 138 ms 中约 42 ms 是逐元素胶水，其中最大的两块：
  - MoE 两个专家全部选中时的加权求和：zeros_like + 「乘 + 加」各两遍，输出是 fp32 的整块隐藏态（前向 5 个 kernel、反向约 10 个）
  - 短卷积块 xn + silu(conv(xn)) · (1 + g)：转置拷贝 + Conv1d + 切片 + 转置 + silu + 乘 + 加（前向约 7 个、反向约 10 个）

这里的参考实现（*_ref）就是模型里原来的 eager 写法；单元测试（test_fused_glue_ops.py）对它们比。
与 eager 的差别都在 fp32 末位：乘加的结合顺序、归约的顺序、exp / sigmoid 的实现；另有两处是「更精确」而不是舍入顺序不同——
卷积块里权重的梯度不再经过 bf16 舍入（eager 的卷积跑在 bf16 上，梯度先被舍成 bf16 再转回 fp32）。
所以放在 OPENASH_TRITON_FUSE5 后面，默认关闭。
"""
import torch

try:
    import triton
    import triton.language as tl
    TRITON_OK = True
except Exception:                      # pragma: no cover
    TRITON_OK = False

_BF16 = torch.bfloat16


# ==== MoE：两个专家全部选中时的加权求和 ========================================================================
if TRITON_OK:
    @triton.jit
    def _moe2_fwd_kernel(E1, E2, W1, W2, Y, D, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        e1 = tl.load(E1 + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        e2 = tl.load(E2 + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(W1 + row)
        w2 = tl.load(W2 + row)
        y = w1 * e1
        y = y + w2 * e2
        tl.store(Y + row * D + offs, y, mask=mask)

    @triton.jit
    def _moe2_bwd_kernel(GY, E1, E2, W1, W2, GE1, GE2, GW1, GW2, D, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        gy = tl.load(GY + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        e1 = tl.load(E1 + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        e2 = tl.load(E2 + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(W1 + row)
        w2 = tl.load(W2 + row)
        tl.store(GE1 + row * D + offs, (gy * w1).to(GE1.dtype.element_ty), mask=mask)
        tl.store(GE2 + row * D + offs, (gy * w2).to(GE2.dtype.element_ty), mask=mask)
        tl.store(GW1 + row, tl.sum(gy * e1, axis=0))
        tl.store(GW2 + row, tl.sum(gy * e2, axis=0))


def moe2_mix_ref(e1, e2, w1, w2):
    """e1、e2 (B,S,D) bf16（两个专家的输出）；w1、w2 (B,S,1) fp32（路由权重）。
    与 MoEFeedForward 快路径逐字相同：y = zeros_like(x); y = y + w1 * e1; y = y + w2 * e2。结果是 fp32。"""
    y = torch.zeros_like(e1)
    y = y + w1 * e1
    y = y + w2 * e2
    return y


class _Moe2MixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e1, e2, w1, w2):
        B, S, D = e1.shape
        ctx.save_for_backward(e1, e2, w1, w2)
        y = torch.empty((B * S, D), dtype=torch.float32, device=e1.device)
        _moe2_fwd_kernel[(B * S,)](e1, e2, w1, w2, y, D, BLOCK=triton.next_power_of_2(D), num_warps=4)
        return y.view(B, S, D)

    @staticmethod
    def backward(ctx, gy):
        e1, e2, w1, w2 = ctx.saved_tensors
        B, S, D = e1.shape
        ge1, ge2 = torch.empty_like(e1), torch.empty_like(e2)
        gw1, gw2 = (torch.empty((B * S,), dtype=torch.float32, device=e1.device) for _ in range(2))
        _moe2_bwd_kernel[(B * S,)](gy, e1, e2, w1, w2, ge1, ge2, gw1, gw2, D, BLOCK=triton.next_power_of_2(D), num_warps=4)
        return ge1, ge2, gw1.view(B, S, 1), gw2.view(B, S, 1)


def moe2_mix(e1, e2, w1, w2):
    """融合路径；条件不满足（非 CUDA、类型不对、形状不对）时回落到参考实现。"""
    if not (TRITON_OK and e1.is_cuda and e1.dtype == _BF16 and e2.dtype == _BF16 and e1.is_contiguous() and e2.is_contiguous()
            and e1.shape == e2.shape and w1.dtype == torch.float32 and w2.dtype == torch.float32
            and w1.shape == (e1.shape[0], e1.shape[1], 1) and w2.shape == w1.shape and w1.is_contiguous() and w2.is_contiguous()
            and e1.shape[0] * e1.shape[1] > 0):
        return moe2_mix_ref(e1, e2, w1, w2)
    return _Moe2MixFn.apply(e1, e2, w1, w2)


# ==== 短卷积块：xn + silu(conv(xn)) · (1 + g) ==================================================================
if TRITON_OK:
    @triton.jit
    def _conv_block_fwd_kernel(X, Wt, G, Y, XC, S, D, BT: tl.constexpr, BD: tl.constexpr, K: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        t0 = tl.program_id(1) * BT
        db = tl.program_id(2)
        ts = t0 + tl.arange(0, BT)
        ds = db * BD + tl.arange(0, BD)
        dm = ds < D
        tm = ts < S
        base = b * S * D
        acc = tl.zeros((BT, BD), dtype=tl.float32)
        for j in tl.static_range(K):                      # 输出 ts 的第 j 个抽头读输入行 ts − (K−1) + j；左补零
            idx = ts - (K - 1) + j
            m = ((idx >= 0) & tm)[:, None] & dm[None, :]
            x = tl.load(X + base + idx[:, None].to(tl.int64) * D + ds[None, :], mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
            wj = tl.load(Wt + ds * K + j, mask=dm, other=0.0).to(tl.bfloat16).to(tl.float32)
            acc += x * wj[None, :]
        xc = acc.to(tl.bfloat16)                          # 卷积在 bf16 上跑（autocast）：输出舍成 bf16
        xf = xc.to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-xf))
        a = (xf * sig).to(tl.bfloat16)                    # silu 的输出是 bf16 张量
        g = tl.load(G + ds, mask=dm, other=0.0)
        xn = tl.load(X + base + ts[:, None].to(tl.int64) * D + ds[None, :], mask=tm[:, None] & dm[None, :], other=0.0)
        y = xn + a.to(tl.float32) * (1.0 + g)[None, :]
        om = tm[:, None] & dm[None, :]
        tl.store(Y + base + ts[:, None].to(tl.int64) * D + ds[None, :], y, mask=om)
        tl.store(XC + base + ts[:, None].to(tl.int64) * D + ds[None, :], xc, mask=om)

    @triton.jit
    def _conv_block_bwd1_kernel(GY, X, Wt, G, XC, GXC, PG, PW, S, D, NTB, BT: tl.constexpr, BD: tl.constexpr, K: tl.constexpr):
        # 第一遍：算卷积输出的梯度 gxc（bf16，存盘），并对门与权重的梯度做块内部分和
        b = tl.program_id(0).to(tl.int64)
        tb = tl.program_id(1)
        db = tl.program_id(2)
        ts = tb * BT + tl.arange(0, BT)
        ds = db * BD + tl.arange(0, BD)
        dm = ds < D
        tm = ts < S
        base = b * S * D
        off = base + ts[:, None].to(tl.int64) * D + ds[None, :]
        om = tm[:, None] & dm[None, :]
        gy = tl.load(GY + off, mask=om, other=0.0)
        xf = tl.load(XC + off, mask=om, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-xf))
        a = (xf * sig).to(tl.bfloat16).to(tl.float32)     # 前向里实际用到的（已舍成 bf16 的）silu 输出
        g = tl.load(G + ds, mask=dm, other=0.0)
        gs = gy * (1.0 + g)[None, :]                      # 进入乘法的梯度（fp32）
        ga = gs.to(tl.bfloat16).to(tl.float32)            # silu 的输出是 bf16 张量：autograd 先把梯度舍成 bf16
        gxc = ga * (sig * (1.0 + xf * (1.0 - sig)))       # ATen silu_backward 的写法
        gxc = gxc.to(tl.bfloat16)
        tl.store(GXC + off, gxc, mask=om)
        gxf = gxc.to(tl.float32)
        # 门的梯度：Σ_{b,t} gy · a（块内部分和）
        tl.store(PG + (b * NTB + tb) * D + ds, tl.sum(gy * a, axis=0), mask=dm)
        # 权重的梯度：Σ_{b,t} gxc · x[t−(K−1)+j]（块内部分和，每个抽头一项）
        for j in tl.static_range(K):
            idx = ts - (K - 1) + j
            m = ((idx >= 0) & tm)[:, None] & dm[None, :]
            x = tl.load(X + base + idx[:, None].to(tl.int64) * D + ds[None, :], mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
            tl.store(PW + ((b * NTB + tb) * D + ds) * K + j, tl.sum(gxf * x, axis=0), mask=dm)

    @triton.jit
    def _conv_block_bwd2_kernel(GY, Wt, GXC, GXN, S, D, BT: tl.constexpr, BD: tl.constexpr, K: tl.constexpr):
        # 第二遍：输入的梯度 gxn = gy + Σ_j w[j] · gxc[t + (K−1) − j]（卷积输入的梯度是 bf16，再转回 fp32 与残差支路的梯度相加）
        b = tl.program_id(0).to(tl.int64)
        t0 = tl.program_id(1) * BT
        db = tl.program_id(2)
        ts = t0 + tl.arange(0, BT)
        ds = db * BD + tl.arange(0, BD)
        dm = ds < D
        tm = ts < S
        base = b * S * D
        acc = tl.zeros((BT, BD), dtype=tl.float32)
        for j in tl.static_range(K):
            idx = ts + (K - 1) - j
            m = ((idx < S) & tm)[:, None] & dm[None, :]
            gj = tl.load(GXC + base + idx[:, None].to(tl.int64) * D + ds[None, :], mask=m, other=0.0).to(tl.float32)
            wj = tl.load(Wt + ds * K + j, mask=dm, other=0.0).to(tl.bfloat16).to(tl.float32)
            acc += gj * wj[None, :]
        gy = tl.load(GY + base + ts[:, None].to(tl.int64) * D + ds[None, :], mask=tm[:, None] & dm[None, :], other=0.0)
        tl.store(GXN + base + ts[:, None].to(tl.int64) * D + ds[None, :], gy + acc.to(tl.bfloat16).to(tl.float32),
                 mask=tm[:, None] & dm[None, :])


def conv_block_ref(xn, conv, gate):
    """参考实现 = DecoderLayer.forward 里的 eager 写法（训练 / 整段路径）。xn (B,S,D) fp32；conv 是模型里那个 nn.Conv1d
    （groups=D、bias=False、padding=K−1）；gate (D,) fp32。必须在 autocast（bf16）下调用：卷积在 bf16 上跑。"""
    with torch.autocast('cuda', dtype=torch.bfloat16):
        xc = conv(xn.transpose(1, 2))[:, :, :xn.shape[1]]
    return xn + torch.nn.functional.silu(xc.transpose(1, 2)) * (1 + gate)


class _ConvBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xn, weight, gate):
        B, S, D = xn.shape
        K = weight.shape[-1]
        ctx.BT, ctx.BD, ctx.K = 64, 128, K
        ctx.grid = (B, triton.cdiv(S, 64), triton.cdiv(D, 128))
        y = torch.empty_like(xn)
        xc = torch.empty((B, S, D), dtype=_BF16, device=xn.device)
        _conv_block_fwd_kernel[ctx.grid](xn, weight, gate, y, xc, S, D, BT=64, BD=128, K=K, num_warps=4)
        ctx.save_for_backward(xn, weight, gate, xc)
        return y

    @staticmethod
    def backward(ctx, gy):
        xn, weight, gate, xc = ctx.saved_tensors
        B, S, D = xn.shape
        K, BT, BD, grid = ctx.K, ctx.BT, ctx.BD, ctx.grid
        ntb = grid[1]
        gxc = torch.empty((B, S, D), dtype=_BF16, device=xn.device)
        pg = torch.empty((B * ntb, D), dtype=torch.float32, device=xn.device)
        pw = torch.empty((B * ntb, D, K), dtype=torch.float32, device=xn.device)
        _conv_block_bwd1_kernel[grid](gy, xn, weight, gate, xc, gxc, pg, pw, S, D, ntb, BT=BT, BD=BD, K=K, num_warps=4)
        gxn = torch.empty_like(xn)
        _conv_block_bwd2_kernel[grid](gy, weight, gxc, gxn, S, D, BT=BT, BD=BD, K=K, num_warps=4)
        return gxn, pw.sum(0).view(weight.shape), pg.sum(0)


def conv_block(xn, weight, gate):
    """融合路径。weight 是 nn.Conv1d 的权重 (D,1,K)。条件：CUDA、fp32 的连续输入、autocast 开着（卷积在 bf16 上跑是 eager 路径的
    数值前提）、核宽与通道数受支持。"""
    if not (TRITON_OK and xn.is_cuda and xn.dtype == torch.float32 and xn.is_contiguous() and torch.is_autocast_enabled()
            and weight.dtype == torch.float32 and gate.dtype == torch.float32 and weight.is_contiguous() and gate.is_contiguous()
            and xn.dim() == 3 and weight.dim() == 3 and weight.shape[1] == 1
            and weight.shape[0] == xn.shape[2] and weight.shape[-1] in (2, 3, 4) and gate.shape == (xn.shape[2],)
            and xn.shape[0] > 0 and xn.shape[1] > 0):
        return conv_block_ref(xn, _as_conv(weight), gate)
    return _ConvBlockFn.apply(xn, weight, gate)


def _as_conv(weight):
    c = torch.nn.Conv1d(weight.shape[0], weight.shape[0], weight.shape[-1], padding=weight.shape[-1] - 1,
                        groups=weight.shape[0], bias=False)
    with torch.no_grad():
        c.weight.copy_(weight)
    return c.to(weight.device)
