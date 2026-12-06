# -*- coding: utf-8 -*-
"""fla_pack.py — v5.4-FP：dmk 主记忆送进 FLA 之前的输入打包，融成 前向 1 个 + 反向 1 个 Triton kernel（默认关闭，
OPENASH_TRITON_FUSE=1 且该层满足启用条件时由 open_ash_v3.py 调用）。

eager 路径每个候选步要做的事（open_ash_v3.py `if qq is not None:` 分支）：拼接宽键、L2 归一化、乘每头 β、转置 + 转 fp32、
逐 token 的 β 门、MEM 头的零衰减 / β=1、移位写入的三次拼接——每层十几个访存受限的 kernel，autograd 反向再各来一遍。
这里每个 (batch, 位置) 一个 program，一次算完 8 个头的全部输出。

每个 (b, s, h) 的数学（D = 键宽，dh = c 流身份的宽度，D − dh 为学习扩展；h < mh 为 MEM 头）：
  raw[d]  = c[b, d, s, h]（d < dh） | float(kx[b, h, s, d − dh])（d ≥ dh）
  n       = sqrt(Σ_d raw²) + 1e-6；kn = raw / n；key = kn · β_h
  β_tok   = sigmoid(Σ_d key[d]·w[h, d] + b[h])
  g       = 0（MEM 头）| log_a[b, h, s]        beta = 1（MEM 头）| β_tok
  q       = key（MEM 头且移位）| float(qq[b, h, s, :])
  v       = key（所有头）
  k       = 前一位置的 key（MEM 头且移位；序列首位置用状态携带的 kprev0，没有则用自己的 key）| key
反向是解析式，在 fp32 下一次算出；三个逐头参数（β_h、w、b）的梯度先写每个 program 的部分和，再对 program 维求和
（不用原子加，确定性成立）。唯一不能与 eager 逐位复刻的是求和顺序（归一化、β 门的点积）。

状态（2026-12-06 15:24）：已验证并接入 open_ash_v3.py（随 OPENASH_TRITON_FUSE 启用，默认关闭；单步增量解码不走融合）。
test_fla_pack.py 9 组形状全过（前向最大相对差 ≤ 4e-7，梯度约 1e-7，重复两次逐位相同）；完整模型 test_fused_step.py：
训练步 393.6 → 343.2 ms（本内核 −50.4 ms；连同其余加速项对默认路径 −19.5%），300 步 loss 轨迹无法区分。
本内核单独造成的梯度偏差中位数 3.7e-3：模型里 eager 的 β 门点积在自动混合精度下按 bf16 计算，这里按 fp32。
数字见 REPORT_v35.md「v5.4-FP」。

v5.5-FB（2026-12-06）：fla_pack 多一个参数 qkv_dtype（默认 fp32 = 既有路径逐位不变）。OPENASH_FLA_BF16_IN=1 时 open_ash_v3.py 传
torch.bfloat16：前向在 store 处把 q / k / v 舍入到 bf16（与先出 fp32 再 .to(bfloat16) 逐位相同），反向把传进来的 bf16 梯度
先转回 fp32 再算解析式。g / beta / k_last 仍是 fp32。
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

TRITON_OK = _HAS_TRITON and torch.cuda.is_available()


def fla_pack_ref(qq, c_tok, kx, log_a, beta_h, w, b, kprev0, mh, shift):
    """eager 参考：逐行对应 open_ash_v3.py 的 eager 路径（归一化键 + 每头 β + 逐 token β + MEM 头拆分 + 移位写入）。
    qq: (B, H, S, D)；c_tok: (B, dh, S, H)，fp32 或 bf16（dmk 里它经过 Linear，是 bf16）；kx: (B, H, S, D−dh) 或 None；
    log_a: (B, H, S)。返回 q / k / v: (B, S, H, D) fp32，g / beta: (B, S, H) fp32，k_last: (B, mh, D)（仅移位时有意义）。"""
    B, H, S, D = qq.shape
    dh = c_tok.shape[1]
    cc_perm = c_tok.permute(0, 3, 2, 1)                                   # (B, H, S, dh)
    if D > dh:
        k_x = kx.float()                                                  # (B, H, S, D − dh)：与模型里的 .float() 同值
        cc_perm = torch.cat([cc_perm[..., :dh], k_x], dim=-1)
    kk = cc_perm / (cc_perm.norm(dim=-1, keepdim=True) + 1e-6)
    kk = kk * beta_h.view(1, -1, 1, 1)
    qq_f = qq.permute(0, 2, 1, 3).float()                                 # (B, S, H, D)
    kk_f = kk.permute(0, 2, 1, 3).float()
    vv_f = kk_f.float()                                                   # 所有头的值都是自己的键
    g_f = log_a.permute(0, 2, 1).float()                                  # (B, S, H)
    beta_f = torch.sigmoid(torch.einsum('bshd,hd->bsh', kk_f, w.float()) + b.view(1, 1, -1).float())
    k_last = None
    if mh > 0:
        g_f = torch.cat([torch.zeros_like(g_f[..., :mh]), g_f[..., mh:]], dim=-1)
        beta_f = torch.cat([torch.ones_like(beta_f[..., :mh]), beta_f[..., mh:]], dim=-1)
        if shift:
            mem_k_last = kk_f[:, -1, :mh]
            first_k = kprev0.to(kk_f.dtype).unsqueeze(1) if kprev0 is not None else kk_f[:, :1, :mh]
            k_shift = torch.cat([first_k, kk_f[:, :-1, :mh]], dim=1)
            qq_f = torch.cat([kk_f[:, :, :mh], qq_f[:, :, mh:]], dim=2)
            kk_f = torch.cat([k_shift, kk_f[:, :, mh:]], dim=2)
            k_last = mem_k_last
    return qq_f, kk_f, vv_f, g_f, beta_f, k_last


def _pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


if _HAS_TRITON:
    @triton.jit
    def _pack_fwd_kernel(Q, C, X, LA, BH, W, BB, KP, Qo, Ko, Vo, GO, BO, KL,
                         S, D, DH, MH, H,
                         sq0, sq1, sq2, sq3, sc0, sc1, sc2, sc3, sx0, sx1, sx2, sx3, sl0, sl1, sl2,
                         HAS_KX: tl.constexpr, HAS_KPREV: tl.constexpr, SHIFT: tl.constexpr, MEM: tl.constexpr,
                         BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // S
        s = pid % S
        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        h2 = offs_h[:, None]
        d2 = offs_d[None, :]
        mask_h = offs_h < H
        mask_d = offs_d < D
        mask_id = mask_h[:, None] & mask_d[None, :]
        is_c = offs_d < DH
        is_x = (offs_d >= DH) & mask_d

        # 本位置的键
        raw = tl.load(C + b * sc0 + s * sc2 + h2 * sc3 + d2 * sc1,
                      mask=mask_h[:, None] & is_c[None, :], other=0.0).to(tl.float32)
        if HAS_KX:
            xv = tl.load(X + b * sx0 + s * sx2 + h2 * sx1 + (d2 - DH) * sx3,
                         mask=mask_h[:, None] & is_x[None, :], other=0.0).to(tl.float32)
            raw = raw + xv
        beta_h = tl.load(BH + offs_h, mask=mask_h, other=0.0)                 # (H,) fp32
        n = tl.sqrt(tl.sum(raw * raw, axis=1)) + 1e-6
        key = raw / n[:, None] * beta_h[:, None]
        wv = tl.load(W + h2 * D + d2, mask=mask_id, other=0.0)
        bv = tl.load(BB + offs_h, mask=mask_h, other=0.0)
        bf = tl.sigmoid(tl.sum(key * wv, axis=1) + bv)
        qv = tl.load(Q + b * sq0 + h2 * sq1 + s * sq2 + d2 * sq3, mask=mask_id, other=0.0).to(tl.float32)
        la = tl.load(LA + b * sl0 + offs_h * sl1 + s * sl2, mask=mask_h, other=0.0).to(tl.float32)
        mem = offs_h < MH
        mem2 = mem[:, None]

        if SHIFT:
            key_prev = key
            if MEM:
                has_prev = s > 0
                sp = tl.where(has_prev, s - 1, 0)
                rawp = tl.load(C + b * sc0 + sp * sc2 + h2 * sc3 + d2 * sc1,
                               mask=mem2 & is_c[None, :], other=0.0).to(tl.float32)
                if HAS_KX:
                    xp = tl.load(X + b * sx0 + sp * sx2 + h2 * sx1 + (d2 - DH) * sx3,
                                 mask=mem2 & is_x[None, :], other=0.0).to(tl.float32)
                    rawp = rawp + xp
                npv = tl.sqrt(tl.sum(rawp * rawp, axis=1)) + 1e-6
                key_prev = rawp / npv[:, None] * beta_h[:, None]
                if HAS_KPREV:
                    kp = tl.load(KP + b * MH * D + h2 * D + d2, mask=mem2 & mask_d[None, :], other=0.0).to(tl.float32)
                    key_prev = tl.where(has_prev, key_prev, kp)
                else:
                    key_prev = tl.where(has_prev, key_prev, key)
            q_out = tl.where(mem2, key, qv)
            k_out = tl.where(mem2, key_prev, key)
        else:
            q_out = qv
            k_out = key

        op = pid.to(tl.int64) * (H * D)
        tl.store(Qo + op + h2 * D + d2, q_out, mask=mask_id)
        tl.store(Ko + op + h2 * D + d2, k_out, mask=mask_id)
        tl.store(Vo + op + h2 * D + d2, key, mask=mask_id)
        tl.store(GO + pid * H + offs_h, tl.where(mem, 0.0, la), mask=mask_h)
        tl.store(BO + pid * H + offs_h, tl.where(mem, 1.0, bf), mask=mask_h)
        if SHIFT and MEM:
            if s == S - 1:
                tl.store(KL + b * (MH * D) + h2 * D + d2, key, mask=mem2 & mask_d[None, :])

    @triton.jit
    def _pack_bwd_kernel(Q, C, X, BH, W, BB, GQ, GK, GV, GG, GB, GQo, GCo, GXo, GLAo, PB,
                         S, D, DH, MH, H,
                         sq0, sq1, sq2, sq3, sc0, sc1, sc2, sc3, sx0, sx1, sx2, sx3,
                         gq0, gq1, gq2, gq3, gc0, gc1, gc2, gc3, gx0, gx1, gx2, gx3, gl0, gl1, gl2,
                         HAS_KX: tl.constexpr, HAS_KPREV: tl.constexpr, SHIFT: tl.constexpr, MEM: tl.constexpr,
                         BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr):
        """gkey = gv + [非 MEM 移位头] gk + [MEM 移位头] gq + [MEM 移位头且 s+1<S] gk(s+1)
                 + [MEM 移位头、首位置且无携带键] gk + [h ≥ mh] gβ·σ'·w
           gkn = gkey·β_h；graw = gkn/n − (Σ gkn·raw)/(n²·r)·raw。参数梯度写每个 program 的部分和。
           读前向张量用它们各自的步长（sq* / sc* / sx*），写梯度缓冲区用缓冲区自己的步长（gq* / gc* / gx* / gl*）。"""
        pid = tl.program_id(0)
        b = pid // S
        s = pid % S
        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        h2 = offs_h[:, None]
        d2 = offs_d[None, :]
        mask_h = offs_h < H
        mask_d = offs_d < D
        mask_id = mask_h[:, None] & mask_d[None, :]
        is_c = offs_d < DH
        is_x = (offs_d >= DH) & mask_d
        mem = offs_h < MH
        mem2 = mem[:, None]
        reg = offs_h >= MH

        # 重算前向量
        raw = tl.load(C + b * sc0 + s * sc2 + h2 * sc3 + d2 * sc1,
                      mask=mask_h[:, None] & is_c[None, :], other=0.0).to(tl.float32)
        if HAS_KX:
            xv = tl.load(X + b * sx0 + s * sx2 + h2 * sx1 + (d2 - DH) * sx3,
                         mask=mask_h[:, None] & is_x[None, :], other=0.0).to(tl.float32)
            raw = raw + xv
        beta_h = tl.load(BH + offs_h, mask=mask_h, other=0.0)
        r = tl.sqrt(tl.sum(raw * raw, axis=1))
        n = r + 1e-6
        kn = raw / n[:, None]
        key = kn * beta_h[:, None]
        wv = tl.load(W + h2 * D + d2, mask=mask_id, other=0.0)
        bv = tl.load(BB + offs_h, mask=mask_h, other=0.0)
        bf = tl.sigmoid(tl.sum(key * wv, axis=1) + bv)

        op = pid.to(tl.int64) * (H * D)
        # v5.5-FB：q / k / v 可以按 bf16 产出（qkv_dtype）；这里的梯度先转回 fp32，反向的解析式一律在 fp32 下算
        gq = tl.load(GQ + op + h2 * D + d2, mask=mask_id, other=0.0).to(tl.float32)
        gk = tl.load(GK + op + h2 * D + d2, mask=mask_id, other=0.0).to(tl.float32)
        gv = tl.load(GV + op + h2 * D + d2, mask=mask_id, other=0.0).to(tl.float32)
        gg = tl.load(GG + pid * H + offs_h, mask=mask_h, other=0.0)
        gb = tl.load(GB + pid * H + offs_h, mask=mask_h, other=0.0)

        if SHIFT:
            gk_next = tl.load(GK + op + H * D + h2 * D + d2, mask=mem2 & mask_d[None, :] & (s + 1 < S), other=0.0).to(tl.float32)
            # 没有携带前一位置键时，首位置写入的是自己的键 → 它还要再接收一份 k 的梯度
            first_own = (s == 0) & (not HAS_KPREV)
            gkey = gv + tl.where(mem2, gq, gk) + tl.where(mem2, gk_next, 0.0) + tl.where(mem2 & first_own, gk, 0.0)
            gq_out = tl.where(mem2, 0.0, gq)
        else:
            gkey = gv + gk
            gq_out = gq
        dz = tl.where(reg, gb * bf * (1.0 - bf), 0.0)                         # (H,) 只有非 MEM 头有 β 门
        gkey = gkey + dz[:, None] * wv
        gkn = gkey * beta_h[:, None]
        dot = tl.sum(gkn * raw, axis=1)
        rs = tl.where(r > 0, r, 1.0)
        graw = gkn / n[:, None] - (dot / (n * n * rs))[:, None] * raw

        tl.store(GQo + b * gq0 + h2 * gq1 + s * gq2 + d2 * gq3, gq_out.to(GQo.dtype.element_ty), mask=mask_id)
        tl.store(GCo + b * gc0 + s * gc2 + h2 * gc3 + d2 * gc1,
                 tl.where(is_c[None, :], graw, 0.0).to(GCo.dtype.element_ty), mask=mask_h[:, None] & is_c[None, :])
        if HAS_KX:
            tl.store(GXo + b * gx0 + h2 * gx1 + s * gx2 + (d2 - DH) * gx3,
                     tl.where(is_x[None, :], graw, 0.0).to(GXo.dtype.element_ty), mask=mask_h[:, None] & is_x[None, :])
        tl.store(GLAo + b * gl0 + offs_h * gl1 + s * gl2, tl.where(reg, gg, 0.0), mask=mask_h)
        # 部分和：每行 [Σ gkey·kn (β_h) | dz·key[d] (w) | dz (b)]；首尾两列按 head 一维存，中间一段是 (H, D) 的二维存
        pbase = PB + pid.to(tl.int64) * (H * (D + 2)) + offs_h * (D + 2)       # (H,)
        tl.store(pbase, tl.sum(gkey * kn, axis=1), mask=mask_h)
        tl.store(pbase[:, None] + 1 + d2, dz[:, None] * key, mask=mask_id)
        tl.store(pbase + 1 + D, dz, mask=mask_h)


class _FlaPackFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qq, c_tok, kx, log_a, beta_h, w, b, kprev0, mh, shift, qkv_dtype):
        B, H, S, D = qq.shape
        dh, e = c_tok.shape[1], D - c_tok.shape[1]
        dev = qq.device
        # v5.5-FB：q / k / v 的产出类型由 qkv_dtype 给出（默认 fp32 = 既有路径；bf16 时在 store 处舍入，数学不变）
        q = torch.empty((B, S, H, D), dtype=qkv_dtype, device=dev)
        k = torch.empty((B, S, H, D), dtype=qkv_dtype, device=dev)
        v = torch.empty((B, S, H, D), dtype=qkv_dtype, device=dev)
        g = torch.empty((B, S, H), dtype=torch.float32, device=dev)
        beta = torch.empty((B, S, H), dtype=torch.float32, device=dev)
        k_last = torch.empty((B, mh, D), dtype=torch.float32, device=dev) if (shift and mh > 0) else q[:0]
        dummy = c_tok
        _pack_fwd_kernel[(B * S,)](
            qq, c_tok, kx if e > 0 else dummy, log_a, beta_h, w, b, kprev0 if kprev0 is not None else dummy,
            q, k, v, g, beta, k_last,
            S, D, dh, mh, H,
            *qq.stride(), *c_tok.stride(), *(kx.stride() if e > 0 else (0, 0, 0, 0)), *log_a.stride(),
            HAS_KX=(e > 0), HAS_KPREV=(kprev0 is not None), SHIFT=bool(shift), MEM=(mh > 0),
            BLOCK_H=_pow2(H), BLOCK_D=_pow2(D), num_warps=4)
        ctx.save_for_backward(qq, c_tok, kx, log_a, beta_h, w, b)
        ctx.meta = (B, H, S, D, dh, mh, bool(shift), e > 0, kprev0 is not None)
        return q, k, v, g, beta, k_last.detach()      # k_last 只作状态携带：不传梯度（整段训练里它不参与损失）

    @staticmethod
    def backward(ctx, gq, gk, gv, gg, gb, _gkl):
        qq, c_tok, kx, log_a, beta_h, w, b = ctx.saved_tensors
        B, H, S, D, dh, mh, shift, has_kx, has_kprev = ctx.meta
        dev = qq.device
        gqq = torch.empty(qq.shape, dtype=qq.dtype, device=dev)
        gc = torch.empty(c_tok.shape, dtype=c_tok.dtype, device=dev)       # c_tok 可能是 bf16（经过 Linear）：梯度按它的类型存
        gx = torch.empty(kx.shape, dtype=kx.dtype, device=dev) if has_kx else None
        gla = torch.empty(log_a.shape, dtype=torch.float32, device=dev)
        pb = torch.empty((B * S, H, D + 2), dtype=torch.float32, device=dev)
        _pack_bwd_kernel[(B * S,)](
            qq, c_tok, kx if has_kx else gc, beta_h, w, b,
            gq.contiguous(), gk.contiguous(), gv.contiguous(), gg.contiguous(), gb.contiguous(),
            gqq, gc, gx if has_kx else gc, gla, pb,
            S, D, dh, mh, H,
            *qq.stride(), *c_tok.stride(), *(kx.stride() if has_kx else (0, 0, 0, 0)),
            *gqq.stride(), *gc.stride(), *(gx.stride() if has_kx else (0, 0, 0, 0)), *gla.stride(),
            HAS_KX=has_kx, HAS_KPREV=has_kprev, SHIFT=shift, MEM=(mh > 0),
            BLOCK_H=_pow2(H), BLOCK_D=_pow2(D), num_warps=4)
        p = pb.sum(0)                                                     # (H, D+2) 对 program 维求和：确定性
        return gqq, gc, gx, gla, p[:, 0].contiguous(), p[:, 1:1 + D].contiguous(), p[:, 1 + D].contiguous(), None, None, None, None


def fla_pack(qq, c_tok, kx, log_a, beta_h, w, b, kprev0=None, mh=0, shift=False, qkv_dtype=torch.float32):
    """返回 (q, k, v, g, beta, k_last)：q / k / v (B,S,H,D)，类型为 qkv_dtype（默认 fp32；v5.5-FB 可给 torch.bfloat16），
    g / beta (B,S,H) fp32，k_last (B,mh,D) fp32（移位时）。
    启用条件不满足（非 CUDA、无 Triton、c_tok 不是 fp32/bf16、log_a 不是 fp32、键比身份窄）时回退到 eager 参考。"""
    B, H, S, D = qq.shape
    ok = (TRITON_OK and qq.is_cuda and c_tok.dtype in (torch.float32, torch.bfloat16) and log_a.dtype == torch.float32
          and qkv_dtype in (torch.float32, torch.bfloat16)
          and D >= c_tok.shape[1] and c_tok.shape[1] > 0 and (kx is not None or D == c_tok.shape[1]))
    if not ok:
        q, k, v, g, beta, k_last = fla_pack_ref(qq, c_tok, kx, log_a, beta_h, w, b, kprev0, mh, shift)
        if qkv_dtype != torch.float32:
            q, k, v = q.to(qkv_dtype), k.to(qkv_dtype), v.to(qkv_dtype)
        return q, k, v, g, beta, k_last
    return _FlaPackFn.apply(qq, c_tok, kx, log_a, beta_h.contiguous(), w.contiguous(), b.contiguous(), kprev0, int(mh),
                            bool(shift), qkv_dtype)
