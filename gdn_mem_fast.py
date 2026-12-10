# -*- coding: utf-8 -*-
"""gdn_mem_fast.py — GM-3 的 MEM 头「键构成」的融合实现（压耗时的第一步；默认不启用，启用方式见文末 enable_fast_keys）。

eager 路径（baseline_gdn_mem.MemHeads.keys，identity_share = 0.5）：
    c  = c.float()  / (c.float().norm(-1, keepdim)  + 1e-6) * sqrt(0.5)
    kx = kx.float() / (kx.float().norm(-1, keepdim) + 1e-6) * sqrt(0.5)
    k  = cat([c, kx], -1);  k = k / (k.norm(-1, keepdim) + 1e-6)
在 autograd 里是二十多个逐元素 / 归约小算子，各把 (32, 384, 3, 256) 的 fp32 张量读写一遍：剖析（profile_dy_gdnm3_tf5.out）里
前向约 1.2 ms、反向约 6.5 ms 每步。这里换成一对 Triton kernel：前向一遍、反向一遍，一行 = (batch, 位置, 头)。

数值：全部在 fp32 里算，与 eager 只差归一化的求和顺序与「先除后乘 / 先乘后除」的舍入（fp32 末位）；autocast 下输入输出是 bf16，
与 eager 相同。反向的公式（cn = ‖c‖ + eps，cu = c·a / cn，kk = [cu ‖ xu]，n = ‖kk‖ + eps，k = kk / n）：
    dL/dkk = g / n − (g·kk) · kk / (n² ‖kk‖)
    dL/dc  = a · (dL/dcu / cn − c · (c · dL/dcu) / (cn² ‖c‖))，kx 同理。
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _mem_keys_fwd_kernel(c_ptr, kx_ptr, k_ptr, D: tl.constexpr, E: tl.constexpr, BD: tl.constexpr, BE: tl.constexpr,
                         A: tl.constexpr, B: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    od = tl.arange(0, BD)
    oe = tl.arange(0, BE)
    mc = od < D
    mx = oe < E
    c = tl.load(c_ptr + row * D + od, mask=mc, other=0.0).to(tl.float32)
    kx = tl.load(kx_ptr + row * E + oe, mask=mx, other=0.0).to(tl.float32)
    cn = tl.sqrt(tl.sum(c * c, 0)) + EPS
    kn = tl.sqrt(tl.sum(kx * kx, 0)) + EPS
    cu = c / cn * A
    xu = kx / kn * B
    n = tl.sqrt(tl.sum(cu * cu, 0) + tl.sum(xu * xu, 0)) + EPS
    tl.store(k_ptr + row * (D + E) + od, (cu / n).to(k_ptr.dtype.element_ty), mask=mc)
    tl.store(k_ptr + row * (D + E) + D + oe, (xu / n).to(k_ptr.dtype.element_ty), mask=mx)


@triton.jit
def _mem_keys_bwd_kernel(c_ptr, kx_ptr, g_ptr, dc_ptr, dkx_ptr, D: tl.constexpr, E: tl.constexpr, BD: tl.constexpr,
                         BE: tl.constexpr, A: tl.constexpr, B: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    od = tl.arange(0, BD)
    oe = tl.arange(0, BE)
    mc = od < D
    mx = oe < E
    c = tl.load(c_ptr + row * D + od, mask=mc, other=0.0).to(tl.float32)
    kx = tl.load(kx_ptr + row * E + oe, mask=mx, other=0.0).to(tl.float32)
    g1 = tl.load(g_ptr + row * (D + E) + od, mask=mc, other=0.0).to(tl.float32)
    g2 = tl.load(g_ptr + row * (D + E) + D + oe, mask=mx, other=0.0).to(tl.float32)
    cn = tl.sqrt(tl.sum(c * c, 0)) + EPS
    kn = tl.sqrt(tl.sum(kx * kx, 0)) + EPS
    cu = c / cn * A
    xu = kx / kn * B
    n = tl.sqrt(tl.sum(cu * cu, 0) + tl.sum(xu * xu, 0)) + EPS
    r = n - EPS
    s = tl.sum(g1 * cu, 0) + tl.sum(g2 * xu, 0)
    # 范数那一项在零向量处取 0（与 torch 的 linalg_vector_norm 反向一致）；「除以 (范数 + eps)」的第一项保留（eager 在零向量处给出的就是它）
    dcu = g1 / n - tl.where(r > 0, (s / (n * n * r)) * cu, 0.0)
    dxu = g2 / n - tl.where(r > 0, (s / (n * n * r)) * xu, 0.0)
    rc = cn - EPS
    rk = kn - EPS
    sc = tl.sum(c * dcu, 0)
    sx = tl.sum(kx * dxu, 0)
    dc = A * (dcu / cn - tl.where(rc > 0, (sc / (cn * cn * rc)) * c, 0.0))
    dkx = B * (dxu / kn - tl.where(rk > 0, (sx / (kn * kn * rk)) * kx, 0.0))
    tl.store(dc_ptr + row * D + od, dc.to(dc_ptr.dtype.element_ty), mask=mc)
    tl.store(dkx_ptr + row * E + oe, dkx.to(dkx_ptr.dtype.element_ty), mask=mx)


def _pow2(n):
    return 1 << (n - 1).bit_length()


class _MemKeysFn(torch.autograd.Function):
    """k = norm([norm(c)·a ‖ norm(kx)·b])。c: (..., D)，kx: (..., E)，逐最后一维；输出 (..., D + E)，dtype 同 c。"""

    @staticmethod
    def forward(ctx, c, kx, a, b):
        D, E = c.shape[-1], kx.shape[-1]
        out = torch.empty((*c.shape[:-1], D + E), device=c.device, dtype=c.dtype)
        n = c.numel() // D
        _mem_keys_fwd_kernel[(n,)](c, kx, out, D=D, E=E, BD=_pow2(D), BE=_pow2(E), A=float(a), B=float(b), EPS=1e-6,
                                   num_warps=4)
        ctx.save_for_backward(c, kx)
        ctx.ab = (float(a), float(b))
        return out

    @staticmethod
    def backward(ctx, g):
        c, kx = ctx.saved_tensors
        D, E = c.shape[-1], kx.shape[-1]
        g = g.contiguous()
        dc = torch.empty_like(c)
        dkx = torch.empty_like(kx)
        n = c.numel() // D
        _mem_keys_bwd_kernel[(n,)](c, kx, g, dc, dkx, D=D, E=E, BD=_pow2(D), BE=_pow2(E), A=ctx.ab[0], B=ctx.ab[1],
                                   EPS=1e-6, num_warps=4)
        return dc, dkx, None, None


def keys_fast(c, kx, share):
    """与 MemHeads.keys（identity_share = share）同一个函数。"""
    return _MemKeysFn.apply(c, kx, math.sqrt(share), math.sqrt(1.0 - share))


def enable_fast_keys():
    """把 baseline_gdn_mem.MemHeads.keys 换成融合版（只对 identity_share 不为 None 的变体生效；gm / gm2 仍走原来的代码）。
    默认不调用——现行评测与训练路径逐位不变。"""
    import baseline_gdn_mem as G

    def keys(self, x, ids):
        B, S, _ = x.shape
        H, K, D = self.heads, self.kv_dim, self.id_dim
        c = self.c_proj(self._codebook(ids)).view(B, S, H, D)
        kx = self.k_extra(x).view(B, S, H, K - D)
        if self.identity_share is None:
            k = torch.cat([c, kx], dim=-1)
        else:
            return keys_fast(c, kx, self.identity_share)
        return k / (k.norm(dim=-1, keepdim=True) + 1e-6)

    G.MemHeads.keys = keys
