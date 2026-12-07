# -*- coding: utf-8 -*-
"""fused_decay_ops.py — v5.6-TF3：衰减最大值扫描（triton_ops.DecayScanFn）反向的重写（默认关闭，OPENASH_TRITON_FUSE3=1 时启用）。

依据（2026-12-07 热点表）：DecayScanFn 的反向每步约 18 ms（约 8%），分两部分——
  (a) 用 torch 重算 5 个反向系数（pre / g / sig / rp / xwin / rho / kap / kapx），约 20 个在 (B, DH, S, H) 整块 fp32 张量上的
      逐元素 kernel，每步合计约 8 ms；这里融成 1 个 kernel（_decay_coef_kernel），只读 c / e / state / v / b 一遍。
  (b) 串行 BPTT kernel（_decay_bwd_kernel）：只有 B·H = 256 个 program、每个串行走 S = 384 步，每步等 6 次访存的延迟，
      每步合计约 11.5 ms。这里把循环按 4 步展开（_decay_bwd_kernel4）：一次把连续 4 个位置的 6 组系数全部载入，再顺序做 4 步
      依赖计算，串行链缩短到 1/4；对每个 lane 来说连续 4 个位置正好是一条 128 字节的缓存行。梯度 gv / gb 的两个大归约与
      gc 的类型转换也并进这个 kernel（逐 program 累加，最后只对 B 维求和）。

数值：每一步的算术与原 kernel 同式同序（R_j = ge_j + ρ_{j+1}·R_{j+1}，dpre = −R_j·rp·κ，……），gc 预期与原实现逐位或只差末位；
系数里的 exp / softplus / sigmoid 与 torch 的库函数可能差末位；gv / gb 的求和顺序不同（原：torch 的归约树；现：先沿 S 顺序
累加再沿 B 求和），差 fp32 末位。所以放在独立开关后面，不与此前的任何配置混用。test_fused_decay_ops.py 以原实现为对照。
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

TRITON_OK = _HAS_TRITON and torch.cuda.is_available()


def _pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


if _HAS_TRITON:
    @triton.jit
    def _decay_coef_kernel(C, E, ST, V, BP, RP, MX, RHO, KAP, KAPX, S, DH, H, N,
                           HAS_INIT: tl.constexpr, BLOCK: tl.constexpr):
        """一维铺平：下标 → (b, d, s, h)。布局 (B, DH, S, H)，h 连续。"""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < N
        h = offs % H
        t = offs // H
        s = t % S
        d = (t // S) % DH
        b = t // (S * DH)
        c = tl.load(C + offs, mask=mask, other=0.0).to(tl.float32)
        vi = d * H + h
        pv = tl.load(V + vi, mask=mask, other=0.0).to(tl.float32)
        pb = tl.load(BP + vi, mask=mask, other=0.0).to(tl.float32)
        pre = c * pv + pb
        sp = tl.where(pre > 20.0, pre, tl.log(1.0 + tl.exp(pre)))     # torch.nn.functional.softplus（beta=1，阈值 20）
        g = tl.exp(-sp)
        sig = tl.sigmoid(pre)
        ep = tl.load(E + offs - H, mask=mask & (s >= 1), other=0.0).to(tl.float32)      # e_{j-1}
        if HAS_INIT:
            st = tl.load(ST + (b * DH + d) * H + h, mask=mask & (s == 0), other=0.0).to(tl.float32)
            ep = tl.where(s == 0, st, ep)
        else:
            ep = tl.where(s == 0, -1e30, ep)
        xw = (c > g * ep).to(tl.float32)
        if not HAS_INIT:
            xw = tl.where(s == 0, 1.0, xw)
        rho = (1.0 - xw) * g
        kap = rho * sig
        kapx = kap * c
        tl.store(RP + offs, ep, mask=mask)
        tl.store(MX + offs, xw, mask=mask)
        tl.store(RHO + offs, rho, mask=mask)
        tl.store(KAP + offs, kap, mask=mask)
        tl.store(KAPX + offs, kapx, mask=mask)

    @triton.jit
    def _decay_bwd_kernel4(ge_ptr, rp_ptr, mx_ptr, rho_ptr, kap_ptr, kapx_ptr, v_ptr, b_ptr,
                           gc_ptr, gd_ptr, gdx_ptr, r0_ptr, pgv_ptr, pgb_ptr,
                           S, DH, H,
                           sg0, sg1, sg2, sg3,
                           BLOCK_DH: tl.constexpr):
        """一个 program 负责 (b, h) 的 DH 条 lane；先走余数步，再按 4 步一组从后往前。"""
        pid = tl.program_id(0).to(tl.int64)
        b = pid // H
        h = pid % H
        offs = tl.arange(0, BLOCK_DH)
        lmask = offs < DH
        pv = tl.load(v_ptr + offs * H + h, mask=lmask, other=0.0).to(tl.float32)
        base = b * sg0 + h * sg3 + offs.to(tl.int64) * sg1
        R = tl.zeros([BLOCK_DH], tl.float32)
        rho_c = tl.zeros([BLOCK_DH], tl.float32)   # ρ_{j+1}
        acc_gd = tl.zeros([BLOCK_DH], tl.float32)
        acc_gdx = tl.zeros([BLOCK_DH], tl.float32)
        nfull = (S // 4) * 4
        for jj in range(0, S - nfull):              # 余数步：j = S-1 … nfull
            j = S - 1 - jj
            off_j = base + j * sg2
            Rj = tl.load(ge_ptr + off_j, mask=lmask, other=0.0).to(tl.float32) + rho_c * R
            mx = tl.load(mx_ptr + off_j, mask=lmask, other=0.0).to(tl.float32)
            kp = tl.load(kap_ptr + off_j, mask=lmask, other=0.0).to(tl.float32)
            kpx = tl.load(kapx_ptr + off_j, mask=lmask, other=0.0).to(tl.float32)
            rp = tl.load(rp_ptr + off_j, mask=lmask, other=0.0).to(tl.float32)
            dpre = -Rj * rp * kp
            tl.store(gc_ptr + off_j, (mx * Rj + dpre * pv).to(gc_ptr.dtype.element_ty), mask=lmask)
            gdx = -Rj * rp * kpx
            tl.store(gdx_ptr + off_j, gdx, mask=lmask)
            tl.store(gd_ptr + off_j, dpre, mask=lmask)
            acc_gd += dpre
            acc_gdx += gdx
            rho_c = tl.load(rho_ptr + off_j, mask=lmask, other=0.0).to(tl.float32)
            R = Rj
        idx = tl.arange(0, 4)
        for k in range(0, S // 4):
            j0 = nfull - 4 * k - 4                     # 本组 j0 … j0+3，从 j0+3 往前
            off = base[None, :] + (j0 + idx)[:, None] * sg2          # (4, BLOCK_DH)
            m4 = lmask[None, :] & (idx[:, None] < 4)                 # 掩掉 DH 之外的 lane（否则会读写到相邻 b 的数据）
            ge4 = tl.load(ge_ptr + off, mask=m4, other=0.0).to(tl.float32)
            mx4 = tl.load(mx_ptr + off, mask=m4, other=0.0).to(tl.float32)
            kp4 = tl.load(kap_ptr + off, mask=m4, other=0.0).to(tl.float32)
            kpx4 = tl.load(kapx_ptr + off, mask=m4, other=0.0).to(tl.float32)
            rp4 = tl.load(rp_ptr + off, mask=m4, other=0.0).to(tl.float32)
            rho4 = tl.load(rho_ptr + off, mask=m4, other=0.0).to(tl.float32)
            out_gc = tl.zeros([4, BLOCK_DH], tl.float32)
            out_gd = tl.zeros([4, BLOCK_DH], tl.float32)
            out_gdx = tl.zeros([4, BLOCK_DH], tl.float32)
            for i in tl.static_range(4):
                sel = (idx == (3 - i))[:, None]
                Rj = tl.sum(tl.where(sel, ge4, 0.0), axis=0) + rho_c * R
                mx = tl.sum(tl.where(sel, mx4, 0.0), axis=0)
                kp = tl.sum(tl.where(sel, kp4, 0.0), axis=0)
                kpx = tl.sum(tl.where(sel, kpx4, 0.0), axis=0)
                rp = tl.sum(tl.where(sel, rp4, 0.0), axis=0)
                dpre = -Rj * rp * kp
                gdx = -Rj * rp * kpx
                out_gc = tl.where(sel, (mx * Rj + dpre * pv)[None, :], out_gc)
                out_gd = tl.where(sel, dpre[None, :], out_gd)
                out_gdx = tl.where(sel, gdx[None, :], out_gdx)
                acc_gd += dpre
                acc_gdx += gdx
                rho_c = tl.sum(tl.where(sel, rho4, 0.0), axis=0)
                R = Rj
            tl.store(gc_ptr + off, out_gc.to(gc_ptr.dtype.element_ty), mask=m4)
            tl.store(gd_ptr + off, out_gd, mask=m4)
            tl.store(gdx_ptr + off, out_gdx, mask=m4)
        tl.store(r0_ptr + b * (DH * H) + offs * H + h, R, mask=lmask)
        tl.store(pgv_ptr + (b * DH + offs) * H + h, acc_gdx, mask=lmask)
        tl.store(pgb_ptr + (b * DH + offs) * H + h, acc_gd, mask=lmask)


def decay_backward(c, e, state, v, b, ge, needs, has_init):
    """与 triton_ops.DecayScanFn.backward 同样的输入、同样的返回顺序 (gc, gs, gv, gb)，不需要的项返回 None。
    c (B, DH, S, H)；e (B, DH, S, H) fp32；state (B, DH, 1, H) 或 None；v / b (DH, H)；ge 与 e 同形状。"""
    B, DH, S, H = c.shape
    cf = c.float().contiguous()
    ee = e.float().contiguous()
    gef = ge.float().contiguous()
    vf, bf = v.float().contiguous(), b.float().contiguous()
    st = state.float().contiguous() if (has_init and state is not None) else cf
    N = B * DH * S * H
    rp, mx, rho, kap, kapx = (torch.empty((B, DH, S, H), dtype=torch.float32, device=c.device) for _ in range(5))
    _decay_coef_kernel[(triton.cdiv(N, 1024),)](cf, ee, st, vf, bf, rp, mx, rho, kap, kapx, S, DH, H, N,
                                                HAS_INIT=has_init, BLOCK=1024, num_warps=4)
    gc = torch.empty((B, DH, S, H), dtype=c.dtype, device=c.device)
    gd = torch.empty((B, DH, S, H), dtype=torch.float32, device=c.device)
    gdx = torch.empty((B, DH, S, H), dtype=torch.float32, device=c.device)
    r0 = torch.empty(B * DH * H, dtype=torch.float32, device=c.device)
    pgv = torch.empty((B, DH, H), dtype=torch.float32, device=c.device)
    pgb = torch.empty((B, DH, H), dtype=torch.float32, device=c.device)
    _decay_bwd_kernel4[(B * H,)](gef, rp, mx, rho, kap, kapx, vf, bf, gc, gd, gdx, r0, pgv, pgb,
                                 S, DH, H, DH * S * H, S * H, H, 1, BLOCK_DH=_pow2(DH), num_warps=4)
    gv = pgv.sum(0).reshape(-1) if needs[2] else None
    gb = pgb.sum(0).reshape(-1) if needs[3] else None
    gc_out = gc if needs[0] else None
    gs = (rho[:, :, 0, :] * r0.view(B, DH, H)).unsqueeze(2).to(c.dtype) if (has_init and needs[1]) else None
    return gc_out, gs, gv, gb
