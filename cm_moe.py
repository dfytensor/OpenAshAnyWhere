# -*- coding: utf-8 -*-
"""cm_moe.py — OpenASH-SSD 阶段二：Chunk-Sticky Macro-MoE（CM-MoE）+ 提前半块双缓冲异步预加载架构。

核心机制：
  1) 常驻显存核心骨干：106M GM-6（纯官方 FLA GDN 5 层 + 输出端 384 KB EST-PTR）。
  2) 块粘性大专家库（E 个 Macro-Expert）：每个大专家打包 Layer 1..4 的 4 层 SwiGLU FFN（每专家 9.44M 参数 = 18.87 MB bf16 连续块）。
  3) 严格因果「提前半块」路由（Lookahead-16 Chunk-Sticky Routing，块长 C=32）：
     - Chunk 0 ([0..31]) 仅走常驻骨干（零未来泄露）；
     - 对每个 Chunk m >= 1 ([mC .. (m+1)C - 1])，其整块 32 个 token 共用的唯一大专家 e_m 由 Chunk m-1 中段位置
       `mC - C//2`（即提前 16 个 token！）的 Layer 0 输出隐藏态经轻量路由器选出（top-1，带 Switch 负载均衡辅助损失）；
     - 100% 严格因果（只看 >= 16 token 之前的历史），且推理期提前半块触发 1 次连续 18.87 MB 顺序 O_DIRECT 读取，
       **预取命中率由架构构造保证为 100.0%**，I/O 完全藏在后半块 16 个 token 的 GPU 生成窗口里。
  4) 第 0 步逐位恒等：每个大专家的 down_proj 零初始化 → 第 0 步与纯 GM-6 逐位相同。
"""
import math
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_gdn_mem import build_gdn_ptr


class RMSNormSimple(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (y * self.weight.float()).to(x.dtype)


class MacroExpertLayer(nn.Module):
    """单层的 E 个 Macro-Expert SwiGLU FFN：形状 (E, inter, D) / (E, D, inter)。
    推理双缓冲模式下仅需在 GPU 上放 2 个槽位 (18.87 MB × 2 = 37.7 MB)，与 E 总数无关。"""

    def __init__(self, num_experts: int, hidden_size: int = 768, expert_inter: int = 1024):
        super().__init__()
        self.E = int(num_experts)
        self.D = int(hidden_size)
        self.I = int(expert_inter)
        self.norm = RMSNormSimple(self.D)
        # 权重按 (E, in, out) 存放：直接喂给 PyTorch 原生 torch._grouped_mm（单核全专家并行，零 Python 循环）
        self.gate_w = nn.Parameter(torch.empty(self.E, self.D, self.I))
        self.up_w = nn.Parameter(torch.empty(self.E, self.D, self.I))
        self.down_w = nn.Parameter(torch.empty(self.E, self.I, self.D))
        self.init_experts()

    def init_experts(self):
        nn.init.normal_(self.gate_w, mean=0.0, std=0.02)
        nn.init.normal_(self.up_w, mean=0.0, std=0.02)
        # 零初始化使第 0 步逐位等于 GM-6，且第 1 步 down_w 立刻获得非零梯度、第 2 步起路由器与 gate/up 全面激活
        nn.init.zeros_(self.down_w)

    def forward_chunks(self, h_chunks, expert_ids, expert_weights):
        """h_chunks: (N_c, C, D); expert_ids: (N_c,) long; expert_weights: (N_c,) float -> (N_c, C, D)."""
        N_c, C, D = h_chunks.shape
        x = self.norm(h_chunks)
        order = torch.argsort(expert_ids)
        e_sorted = expert_ids.index_select(0, order)
        x_sorted = x.index_select(0, order).reshape(N_c * C, D)
        w_sorted = expert_weights.index_select(0, order).to(x.dtype).view(N_c, 1, 1)
        gmm = getattr(F, 'grouped_mm', None) or getattr(torch, '_grouped_mm', None)
        use_bf16 = torch.is_autocast_enabled() and torch.get_autocast_dtype('cuda') == torch.bfloat16
        if gmm is not None and x_sorted.is_cuda and (x_sorted.dtype == torch.bfloat16 or use_bf16) and (C % 8 == 0):
            # 单核 grouped_mm：零 GPU→CPU 同步，零 Python 专家循环，空专家组原生支持
            counts = torch.bincount(e_sorted, minlength=self.E).to(torch.int32) * C
            offs = counts.cumsum(0, dtype=torch.int32)
            x_bf = x_sorted.to(torch.bfloat16)
            gw = self.gate_w.to(torch.bfloat16)
            uw = self.up_w.to(torch.bfloat16)
            dw = self.down_w.to(torch.bfloat16)
            h_mid = F.silu(gmm(x_bf, gw, offs=offs)) * gmm(x_bf, uw, offs=offs)
            out_sorted = (gmm(h_mid, dw, offs=offs).view(N_c, C, D) * w_sorted.to(torch.bfloat16)).to(x.dtype)
        else:
            counts_l = torch.bincount(e_sorted, minlength=self.E).tolist()
            out_sorted = torch.empty((N_c, C, D), dtype=x.dtype, device=x.device)
            pos = 0
            for e, cnt in enumerate(counts_l):
                if cnt == 0:
                    continue
                xe = x_sorted[pos * C:(pos + cnt) * C]
                gw = self.gate_w[e].to(xe.dtype)
                uw = self.up_w[e].to(xe.dtype)
                dw = self.down_w[e].to(xe.dtype)
                he = F.silu(xe @ gw) * (xe @ uw)
                out_sorted[pos:pos + cnt] = (he @ dw).view(cnt, C, D) * w_sorted[pos:pos + cnt]
                pos += cnt
        out = torch.empty_like(out_sorted)
        out.index_copy_(0, order, out_sorted)
        return out

    @torch.no_grad()
    def forward_single_buf(self, h, buf_gate, buf_up, buf_down, weight_scalar: float = 1.0):
        """推理双缓冲模式：直接用预加载到 GPU 缓冲槽的单个专家权重计算，不访问总权重库。"""
        x = self.norm(h)
        he = F.silu(x @ buf_gate.to(x.dtype)) * (x @ buf_up.to(x.dtype))
        return (he @ buf_down.to(x.dtype)) * weight_scalar


class _Layer0RouterWrap(nn.Module):
    """包在 Layer 0 外面：Layer 0 跑完后立刻用提前半块位置 (m*C - C//2) 的隐藏态计算块级路由。"""

    def __init__(self, block: nn.Module, router_norm: RMSNormSimple, router: nn.Linear,
                 chunk_size: int, lookahead: int, ctx_ref: dict):
        super().__init__()
        self.block = block
        self.router_norm = router_norm
        self.router = router
        self.C = int(chunk_size)
        self.LA = int(lookahead)
        self.__dict__['_ctx_ref'] = ctx_ref

    def forward(self, hidden_states, *args, **kwargs):
        outputs = self.block(hidden_states, *args, **kwargs)
        ctx = self._ctx_ref
        if ctx.get('mode') == 'train_or_full':
            h = outputs[0]                                           # (B, T, D)
            B, T, D = h.shape
            n_full = T // self.C
            if n_full >= 2:
                # Chunk m = 1..n_full-1 的路由位置 = m*C - LA（提前半块，严格因果！）
                # 若末尾还有残块 [n_full*C : T]，同样由 n_full*C - LA 路由
                has_tail = (T > n_full * self.C)
                n_routed = (n_full - 1) + (1 if has_tail else 0)
                r_pos = [m * self.C - self.LA for m in range(1, 1 + n_routed)]
                h_r = self.router_norm(h[:, r_pos, :])               # (B, n_routed, D)
                logits_r = self.router(h_r).float()                  # (B, n_routed, E)
                probs = F.softmax(logits_r, dim=-1)
                top_w, top_e = probs.max(dim=-1)                     # (B, n_routed)
                E = logits_r.shape[-1]
                # Switch-Transformer 负载均衡辅助损失
                f_frac = F.one_hot(top_e.reshape(-1), num_classes=E).float().mean(dim=0)
                p_mean = probs.reshape(-1, E).mean(dim=0)
                ctx['aux_loss'] = float(E) * (f_frac * p_mean).sum()
                ctx['top_e'] = top_e                                 # (B, n_routed)
                ctx['top_w'] = top_w                                 # (B, n_routed)
                ctx['n_full'] = n_full
                ctx['has_tail'] = has_tail
                ctx['expert_counts'] = f_frac.detach()
            else:
                ctx['aux_loss'] = h.new_zeros((), dtype=torch.float32)
                ctx['top_e'] = None
        return outputs


class _LayerMacroWrap(nn.Module):
    """包在 Layer 1..4 外面：把对应 chunk 的大专家输出加进残差流。"""

    def __init__(self, block: nn.Module, expert_layer: MacroExpertLayer, layer_slot: int,
                 chunk_size: int, ctx_ref: dict):
        super().__init__()
        self.block = block
        self.expert_layer = expert_layer
        self.layer_slot = int(layer_slot)                            # 0..3 对应 Layer 1..4
        self.C = int(chunk_size)
        self.__dict__['_ctx_ref'] = ctx_ref

    def forward(self, hidden_states, *args, **kwargs):
        outputs = self.block(hidden_states, *args, **kwargs)
        ctx = self._ctx_ref
        if getattr(self, 'cm_off', False):
            return outputs
        mode = ctx.get('mode')
        if mode == 'train_or_full' and ctx.get('top_e') is not None:
            h = outputs[0]                                           # (B, T, D)
            B, T, D = h.shape
            C = self.C
            n_full = ctx['n_full']
            has_tail = ctx['has_tail']
            top_e, top_w = ctx['top_e'], ctx['top_w']
            pieces = [h[:, :C, :]]                                   # Chunk 0 仅走常驻骨干
            # 完整块 m = 1..n_full-1
            if n_full >= 2:
                h_mid = h[:, C:n_full * C, :].reshape(B * (n_full - 1), C, D)
                e_mid = top_e[:, :n_full - 1].reshape(-1)
                w_mid = top_w[:, :n_full - 1].reshape(-1)
                add_mid = self.expert_layer.forward_chunks(h_mid, e_mid, w_mid).view(B, (n_full - 1) * C, D)
                pieces.append(h[:, C:n_full * C, :] + add_mid)
            # 残块 [n_full*C : T]
            if has_tail:
                t_len = T - n_full * C
                h_tail = h[:, n_full * C:, :]                        # (B, t_len, D)
                e_tail = top_e[:, -1]
                w_tail = top_w[:, -1]
                add_tail = self.expert_layer.forward_chunks(h_tail, e_tail, w_tail)
                pieces.append(h_tail + add_tail)
            outputs = (torch.cat(pieces, dim=1),) + outputs[1:]
        elif mode == 'ssd_double_buf' and ctx.get('active_buf') is not None:
            h = outputs[0]
            bg, bu, bd = ctx['active_buf'][self.layer_slot]
            w_s = ctx.get('active_weight', 1.0)
            outputs = (h + self.expert_layer.forward_single_buf(h, bg, bu, bd, w_s),) + outputs[1:]
        return outputs


class GDNCMMoEWrapper(nn.Module):
    """OpenASH-SSD 阶段二模型：GM-6 骨干 + Chunk-Sticky Macro-MoE（C=32, Lookahead=16）。
    num_experts=0 时退化为纯 GM-6（零新增参数）。"""

    def __init__(self, num_experts: int = 0, expert_inter: int = 1024, chunk_size: int = 32,
                 lookahead: int = 16, aux_coef: float = 0.02, init_seed: int = 2024,
                 alloc_experts: bool = True):
        super().__init__()
        torch.manual_seed(init_seed)
        self.model = build_gdn_ptr()
        self.num_experts = int(num_experts)
        self.expert_inter = int(expert_inter)
        self.chunk_size = int(chunk_size)
        self.lookahead = int(lookahead)
        self.aux_coef = float(aux_coef)
        self._cm_ctx = {'mode': 'off', 'aux_loss': None, 'top_e': None, 'top_w': None,
                        'active_buf': None, 'active_weight': 1.0}
        self.expert_layers = []
        if self.num_experts > 0:
            layers = self.model.model.layers
            with torch.random.fork_rng():
                torch.manual_seed(init_seed + 3037)
                r_norm = RMSNormSimple(768)
                router = nn.Linear(768, self.num_experts, bias=False)
                nn.init.normal_(router.weight, mean=0.0, std=0.02)
                layers[0] = _Layer0RouterWrap(layers[0], r_norm, router, self.chunk_size, self.lookahead, self._cm_ctx)
                for slot, li in enumerate((1, 2, 3, 4)):
                    el = MacroExpertLayer(self.num_experts if alloc_experts else 1, 768, self.expert_inter)
                    layers[li] = _LayerMacroWrap(layers[li], el, slot, self.chunk_size, self._cm_ctx)
                    self.expert_layers.append(el)

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def expert_params_total(self):
        return 4 * self.num_experts * 3 * 768 * self.expert_inter

    @property
    def single_expert_bytes_bf16(self):
        return 4 * 3 * 768 * self.expert_inter * 2

    def forward_loss(self, ids, targets, fused_ce=True, **_):
        labels = torch.cat([targets[:, -1:], targets[:, :-1]], dim=1)
        self._cm_ctx['mode'] = 'train_or_full' if self.num_experts > 0 else 'off'
        self._cm_ctx['aux_loss'] = None
        self._cm_ctx['top_e'] = None
        try:
            out = self.model(input_ids=ids, labels=labels, mem_ids=ids)
            loss = out.loss
            aux = self._cm_ctx.get('aux_loss')
            if self.num_experts > 0 and aux is not None and self.training:
                loss = loss + self.aux_coef * aux
            return loss, aux
        finally:
            self._cm_ctx['mode'] = 'off'
            self._cm_ctx['top_e'] = None
            self._cm_ctx['top_w'] = None

    @torch.no_grad()
    def forward(self, x, state=None, pos_offset=0):
        self._cm_ctx['mode'] = 'train_or_full' if self.num_experts > 0 else 'off'
        self._cm_ctx['top_e'] = None
        try:
            return self.model(input_ids=x, mem_ids=x).logits, None
        finally:
            self._cm_ctx['mode'] = 'off'
            self._cm_ctx['top_e'] = None
            self._cm_ctx['top_w'] = None

    def export_experts_ssd_bin(self, path: str):
        """把所有 E 个大专家按专家号顺序打包成单个 4KB 对齐的裸 bf16 二进制文件（供 O_DIRECT 双缓冲预取）。
        布局：专家 e 占连续块 [e * stride : e * stride + expert_bytes]，内含 Layer 1..4 的 (gate_w, up_w, down_w)。"""
        assert self.num_experts > 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        raw_bytes = self.single_expert_bytes_bf16
        stride = ((raw_bytes + 4095) // 4096) * 4096
        pad = bytes(stride - raw_bytes)
        with open(path, 'wb') as f:
            for e in range(self.num_experts):
                for el in self.expert_layers:
                    for t_ in (el.gate_w[e], el.up_w[e], el.down_w[e]):
                        f.write(t_.detach().to('cpu', dtype=torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes())
                if pad:
                    f.write(pad)
            f.flush()
            os.fsync(f.fileno())
        return stride


class AsyncChunkExpertStreamer:
    """真实冷盘 O_DIRECT 双缓冲大专家异步预加载器：
    仅在主机内存分配 2 个 4KB 对齐 mmap 缓冲 + GPU 分配 2 个 bf16 专家槽（2 × 18.87 MB = 37.7 MB），
    与 SSD 上存放的专家总数 E（64 / 512 / 4096）完全无关！"""

    def __init__(self, bin_path: str, num_experts: int, hidden_size: int = 768, expert_inter: int = 1024):
        self.bin_path = bin_path
        self.E = int(num_experts)
        self.D = int(hidden_size)
        self.I = int(expert_inter)
        self.layer_elems = 3 * self.D * self.I
        self.raw_bytes = 4 * self.layer_elems * 2
        self.stride = ((self.raw_bytes + 4095) // 4096) * 4096
        self.mode = 'O_DIRECT'
        try:
            self.fd = os.open(bin_path, os.O_RDONLY | getattr(os, 'O_DIRECT', 0))
            tmp = mmap.mmap(-1, 4096)
            os.preadv(self.fd, [tmp], 0)
            tmp.close()
        except OSError:
            self.mode = 'pread'
            self.fd = os.open(bin_path, os.O_RDONLY)
        # 2 个预分配 4KB 对齐 CPU 缓冲 + 2 个 GPU 槽位 + 1 个独立复制 CUDA stream
        self.cpu_mmaps = [mmap.mmap(-1, self.stride) for _ in range(2)]
        self.gpu_slots = [torch.empty(4 * self.layer_elems, dtype=torch.bfloat16, device='cuda') for _ in range(2)]
        self.copy_stream = torch.cuda.Stream()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.active_slot = 0

    def _slot_views(self, slot_idx: int):
        flat = self.gpu_slots[slot_idx]
        views = []
        off = 0
        for _ in range(4):
            g = flat[off:off + self.D * self.I].view(self.D, self.I); off += self.D * self.I
            u = flat[off:off + self.D * self.I].view(self.D, self.I); off += self.D * self.I
            d = flat[off:off + self.I * self.D].view(self.I, self.D); off += self.I * self.D
            views.append((g, u, d))
        return views

    def _load_into_slot(self, expert_id: int, slot_idx: int):
        buf = self.cpu_mmaps[slot_idx]
        os.preadv(self.fd, [buf], int(expert_id) * self.stride)
        # 拷贝到独立 CUDA stream 的 GPU 双缓冲槽
        t_cpu = torch.frombuffer(buf, dtype=torch.uint8, count=self.raw_bytes).view(torch.bfloat16)
        with torch.cuda.stream(self.copy_stream):
            self.gpu_slots[slot_idx].copy_(t_cpu, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        return slot_idx, ev

    def prefetch_async(self, expert_id: int):
        next_slot = 1 - self.active_slot
        return self.pool.submit(self._load_into_slot, int(expert_id), next_slot)

    def swap_to_prefetched(self, future):
        slot_idx, ev = future.result()
        torch.cuda.current_stream().wait_event(ev)
        self.active_slot = slot_idx
        return self._slot_views(slot_idx)

    def load_sync(self, expert_id: int):
        fut = self.prefetch_async(expert_id)
        return self.swap_to_prefetched(fut)

    def close(self):
        self.pool.shutdown(wait=True)
        for m in self.cpu_mmaps:
            m.close()
        os.close(self.fd)
