# -*- coding: utf-8 -*-
"""fused_norm_ops.py — v5.3-TF：训练热路径上三条逐元素链的 Triton 融合（默认关闭，OPENASH_TRITON_FUSE=1 时启用）。

依据（2026-12-05 叶子 kernel 剖析，v53dmp，bs32×384，profile_leaf.out）：前向 115 ms 里拷贝 / 类型转换 21 ms、
乘法 15.5 ms、加法 8.6 ms、拼接 6 ms；反向 320 ms 里乘法 46 ms、加法 41 ms、拷贝 25 ms。这些是逐元素访存受限的
kernel，一步训练要发 6600 多个。本文件把其中三条"按行归一化 + 缩放"的链各融成 前向 1 个 + 反向 1 个 kernel：

  1. rms_norm(x, w)             DecoderLayer 的 norm1 / norm2（RMSNorm.forward 的 8 个 kernel；autograd 反向约 12 个）
  2. rms_out_gate(o, pre, w)    KV 读出的 GDN 式输出级：逐 token RMS + per-channel 权重 + sigmoid 输入门（前向 6 个；反向约 12 个）
  3. swiglu(pre, up)            FeedForward 的 silu(gate) * up（前向 2 个；反向约 5 个）

数值约定：kernel 内部按 eager 参考实现的运算顺序与中间舍入逐步复刻（fp32 计算；参考实现里舍入到 bf16 的中间量——
rstd、sigmoid 门、silu 输出——这里同样先舍到 bf16 再升回 fp32）。唯一无法逐位复刻的是行内求和的累加顺序
（torch 的归约树 与 tl.sum 不同，fp32 末位差），所以输出与参考实现"绝大多数元素逐位相同、个别行差一个末位"。
反向是解析式，在 fp32 下一次算出；参考实现的 autograd 链里有若干次 bf16 中间舍入，梯度与之相差在 bf16 舍入量级。

反向公式（y_i = x_i·w_i·g_i·r，r = (mean(x²)+eps)^(−1/2)，g = sigmoid(pre)，a = gy·w·g）：
  gx   = a·r − (r_u³/N)·Σ(a·x)·x          （r 取舍入值作函数值，r_u 取未舍入值算导数；同 torch rsqrt 反向的口径）
  gw   = Σ_rows gy·x·r·g                    （逐 channel；先写各 program 的部分和，再 torch.sum，不用原子加 → 确定性）
  gpre = gy·x·r·w·σ·(1−σ)

参考实现（eager）在文件开头，test_fused_norm_ops.py 以它们为对照。CPU / 无 Triton / 非 CUDA 张量一律回退到参考实现。

状态（2026-12-05 16:45）：已在 GPU 上验证通过——test_fused_norm_ops.py 小形状 8/8、全尺寸（bs32×384）8/8；
完整模型 test_fused_step.py：训练步 426.4 → 393.0 ms（与交叉熵 bf16 反向合计 −7.8%，融合这一项 −14.7 ms），
梯度对默认路径的偏差在 bf16 舍入量级（中位数 3.2e-3），300 步 loss 轨迹无法区分。数字见 REPORT_v35.md。
在此之前的三次记录，留作过程：头两版一次因报表属性名写错、一次被 CPU 机器检查打断，都没有输出；反向公式里均方根项的
系数最初差了一个因子 2，人工复核时在上 GPU 之前改正。
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

TRITON_OK = _HAS_TRITON and torch.cuda.is_available()


# ---------------------------------------------------------------- 参考实现（与 open_ash_v3.py 的 eager 路径逐字对应）
def rms_norm_ref(x, w, eps=1e-6):
    return w * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


def rms_out_gate_ref(o, pre, w, eps=1e-6):
    rms = o.float().pow(2).mean(dim=-1, keepdim=True).add_(eps).rsqrt()
    o = o * rms.to(o.dtype) * w.to(o.dtype).view(1, 1, 1, -1)
    o = o * torch.sigmoid(pre).to(o.dtype)
    return o


def swiglu_ref(pre, up):
    return up * F.silu(pre)


def _pow2(n):
    p = 16
    while p < n:
        p *= 2
    return p


if _HAS_TRITON:
    @triton.jit
    def _rms_fwd_kernel(X, W, P, Y, N, eps,
                        HAS_W: tl.constexpr, HAS_GATE: tl.constexpr, GATE_ROUND: tl.constexpr,
                        ROUND: tl.constexpr, BLOCK: tl.constexpr):
        """一个 program 处理一行：y = (w·x)·r·g。输入输出都是 (M, N) 连续。"""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / N                       # 均方（无效 lane 为 0）
        r = tl.rsqrt(ms + eps)
        if ROUND:                                            # 参考：rsqrt(...).to(x.dtype)，x 为 bf16 时舍入
            r = r.to(tl.bfloat16).to(tl.float32)
        a = x
        if HAS_W:
            w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
            a = w * a                                        # 参考：(w * x) * r 的结合顺序
        a = a * r
        if HAS_GATE:
            pre = tl.load(P + row * N + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.sigmoid(pre)
            if GATE_ROUND:                                   # 参考：sigmoid 在 pre 的 dtype 下输出，再 .to(o.dtype)
                g = g.to(tl.bfloat16).to(tl.float32)
            a = a * g
        tl.store(Y + row * N + offs, a, mask=mask)

    @triton.jit
    def _rms_bwd_kernel(X, W, P, GY, GX, GP, GW, M, N, eps,
                        HAS_W: tl.constexpr, HAS_GATE: tl.constexpr, GATE_ROUND: tl.constexpr,
                        ROUND: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        """一个 program 处理连续 ROWS 行，顺带累加这几行的权重梯度部分和（写到 GW[pid]）。"""
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        accw = tl.zeros([BLOCK], dtype=tl.float32)
        if HAS_W:
            w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        for i in range(ROWS):
            ridx = pid * ROWS + i
            row = ridx.to(tl.int64)
            rmask = mask & (ridx < M)
            x = tl.load(X + row * N + offs, mask=rmask, other=0.0).to(tl.float32)
            gy = tl.load(GY + row * N + offs, mask=rmask, other=0.0).to(tl.float32)
            ms = tl.sum(x * x, axis=0) / N
            ru = tl.rsqrt(ms + eps)
            if ROUND:
                r = ru.to(tl.bfloat16).to(tl.float32)
            else:
                r = ru
            a = gy
            if HAS_GATE:
                pre = tl.load(P + row * N + offs, mask=rmask, other=0.0).to(tl.float32)
                gu = tl.sigmoid(pre)
                if GATE_ROUND:
                    g = gu.to(tl.bfloat16).to(tl.float32)
                else:
                    g = gu
                a = a * g
            if HAS_W:
                a = a * w
            dot = tl.sum(a * x, axis=0)
            gx = a * r - (ru * ru * ru / N) * dot * x
            tl.store(GX + row * N + offs, gx.to(GX.dtype.element_ty), mask=rmask)
            if HAS_GATE:                                     # sigmoid 反向：导数用未舍入的 gu
                gp = gy * x * r * w * gu * (1.0 - gu)
                tl.store(GP + row * N + offs, gp.to(GP.dtype.element_ty), mask=rmask)
            if HAS_W:
                if HAS_GATE:
                    accw += gy * x * r * g
                else:
                    accw += gy * x * r
        if HAS_W:
            tl.store(GW + pid.to(tl.int64) * N + offs, accw, mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(PRE, UP, Y, N, ROUND: tl.constexpr, BLOCK: tl.constexpr):
        """y = up · s，s = silu(pre)（ROUND：s 舍入到 bf16，同 F.silu 在 bf16 下的输出）。"""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        pre = tl.load(PRE + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        s = pre * tl.sigmoid(pre)
        if ROUND:
            s = s.to(tl.bfloat16).to(tl.float32)
        up = tl.load(UP + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + row * N + offs, (up * s).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(PRE, UP, GY, GPRE, GUP, N, ROUND: tl.constexpr, BLOCK: tl.constexpr):
        """g_up = gy·s；g_pre = (gy·up)·σ·(1 + pre·(1−σ))，σ 用未舍入的 sigmoid（同 silu 反向）。
        参考 autograd 的 grad_s = gy·up 会先舍入到 bf16 再进 silu 反向，这里照做（ROUND）。"""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        pre = tl.load(PRE + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(pre)
        s = pre * sig
        if ROUND:
            s = s.to(tl.bfloat16).to(tl.float32)
        up = tl.load(UP + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(GY + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        gs = gy * up
        if ROUND:
            gs = gs.to(tl.bfloat16).to(tl.float32)
        tl.store(GUP + row * N + offs, (gy * s).to(GUP.dtype.element_ty), mask=mask)
        tl.store(GPRE + row * N + offs, (gs * sig * (1.0 + pre * (1.0 - sig))).to(GPRE.dtype.element_ty), mask=mask)


class _RmsScaleFn(torch.autograd.Function):
    """前向 = _rms_fwd_kernel，反向 = _rms_bwd_kernel。输入一律 (M, N) 连续；输出 fp32（同参考实现的类型提升）。"""

    @staticmethod
    def forward(ctx, x, w, pre, eps):
        M, N = x.shape
        y = torch.empty((M, N), dtype=torch.float32, device=x.device)
        gate = pre is not None
        _rms_fwd_kernel[(M,)](x, w, pre if gate else x, y, N, eps,
                              HAS_W=True, HAS_GATE=gate,
                              GATE_ROUND=(gate and pre.dtype == torch.bfloat16),
                              ROUND=(x.dtype == torch.bfloat16), BLOCK=_pow2(N), num_warps=4)
        ctx.save_for_backward(x, w, pre)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, w, pre = ctx.saved_tensors
        M, N = x.shape
        gy = grad_out.contiguous()
        gx = torch.empty_like(x)
        gate = pre is not None
        gpre = torch.empty_like(pre) if gate else None
        ROWS = 8 if N <= 256 else 4
        NB = (M + ROWS - 1) // ROWS
        gwp = torch.empty((NB, N), dtype=torch.float32, device=x.device)
        _rms_bwd_kernel[(NB,)](x, w, pre if gate else x, gy, gx, gpre if gate else gy, gwp, M, N, ctx.eps,
                               HAS_W=True, HAS_GATE=gate,
                               GATE_ROUND=(gate and pre.dtype == torch.bfloat16),
                               ROUND=(x.dtype == torch.bfloat16), ROWS=ROWS, BLOCK=_pow2(N), num_warps=4)
        return gx, gwp.sum(0), gpre, None


class _SwiGLUFn(torch.autograd.Function):
    """y = up · bf16(silu(pre))。"""

    @staticmethod
    def forward(ctx, pre, up):
        M, N = pre.shape
        y = torch.empty((M, N), dtype=up.dtype, device=pre.device)
        _swiglu_fwd_kernel[(M,)](pre, up, y, N, ROUND=(pre.dtype == torch.bfloat16), BLOCK=_pow2(N), num_warps=4)
        ctx.save_for_backward(pre, up)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        pre, up = ctx.saved_tensors
        M, N = pre.shape
        gy = grad_out.contiguous()
        gpre = torch.empty_like(pre)
        gup = torch.empty_like(up)
        _swiglu_bwd_kernel[(M,)](pre, up, gy, gpre, gup, N, ROUND=(pre.dtype == torch.bfloat16), BLOCK=_pow2(N), num_warps=4)
        return gpre, gup


def _rows(t):
    """(..., N) → (M, N) 连续；不可 view 时拷贝（训练热路径上都是连续的）。"""
    n = t.shape[-1]
    return t.contiguous().view(-1, n)


def _usable(*ts):
    return TRITON_OK and all(t.is_cuda and t.dtype in (torch.bfloat16, torch.float32) for t in ts)


def rms_norm(x, w, eps=1e-6):
    """DecoderLayer 的 RMSNorm：w * x * rsqrt(mean(x²)+eps).to(x.dtype)，返回 fp32。"""
    if not _usable(x, w):
        return rms_norm_ref(x, w, eps)
    return _RmsScaleFn.apply(_rows(x), w.contiguous(), None, eps).view(x.shape)


def rms_out_gate(o, pre, w, eps=1e-6):
    """KV 读出的 GDN 式输出级（训练 / 整段路径）：o、w 为 fp32，pre 为门投影输出（形状同 o）。"""
    if not (_usable(o, pre, w) and o.dtype == torch.float32 and w.dtype == torch.float32 and pre.shape == o.shape):
        return rms_out_gate_ref(o, pre, w, eps)
    return _RmsScaleFn.apply(_rows(o), w.contiguous(), _rows(pre), eps).view(o.shape)


def swiglu(pre, up):
    """FeedForward 的 up * silu(pre)（pre、up 同形状同 dtype）。"""
    if not (_usable(pre, up) and up.dtype == pre.dtype and up.shape == pre.shape):
        return swiglu_ref(pre, up)
    return _SwiGLUFn.apply(_rows(pre), _rows(up)).view(pre.shape)
