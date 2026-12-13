# -*- coding: utf-8 -*-
"""cm_moe_v2.py — OpenASH-SSD 阶段二 v2：等计算量拆分 FFN + DeepSeek-V3 式 Sigmoid 无辅助损失偏置负载均衡的 Chunk-Sticky Macro-MoE。

相对 v1（cm_moe.py）的两处精准修复（针对 91c4583 权重范数与 NVMe 测速诊断）：
  1) 消除 1/E 路由信号扼杀与 aux_loss 污染：
     - 路由打分 scores = sigmoid(router(h_r)) ∈ (0, 1)（与 E 无关，恒为 O(1)）；
     - 选专家用动态偏置 e_m = (scores + router_bias).argmax(-1)，专家输出门控用无偏分数 w_m = scores[e_m]；
     - 每训练步结束后在 no_grad 下更新 router_bias += bias_lr * sign(1/E - f_batch)（DeepSeek-V3 Aux-Loss-Free 均衡）；
     - down_w 采用 0.01 小随机初值，让路由器从第 1 步就获得真实 LM 梯度（而非零梯度）。
  2) 消除 +14.8% 额外 FFN 计算税（等活跃参数、等 FLOPs）：
     - 将 GM-6 Layer 1..4 原有 intermediate_size=2016 的稠密 FFN 替换为「1024 常驻共享 FFN + 1024 块粘性大专家」
       （总活跃 FFN 宽度 = 2048 ≈ 纯 GM-6 的 2016，活跃参数 106.4M ≈ 纯 GM-6 105.95M，FLOPs 与纯 GM-6 齐平！）。
     - 注：Chunk 0（前 32 token）也走常驻 1024 共享 FFN + 固定冷启专家 0（仅用常驻或 0 号专家，零未来泄露）。
"""
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_gdn_mem import build_gdn_ptr
from cm_moe import RMSNormSimple, AsyncChunkExpertStreamer


class MacroExpertLayerV2(nn.Module):
    """单层的 E 个 Macro-Expert SwiGLU FFN（v2：小随机初值 0.01，原生 torch._grouped_mm 单核并行）。"""

    def __init__(self, num_experts: int, hidden_size: int = 768, expert_inter: int = 1024):
        super().__init__()
        self.E = int(num_experts)
        self.D = int(hidden_size)
        self.I = int(expert_inter)
        self.norm = RMSNormSimple(self.D)
        self.gate_w = nn.Parameter(torch.empty(self.E, self.D, self.I))
        self.up_w = nn.Parameter(torch.empty(self.E, self.D, self.I))
        self.down_w = nn.Parameter(torch.empty(self.E, self.I, self.D))
        self.init_experts()

    def init_experts(self):
        nn.init.normal_(self.gate_w, mean=0.0, std=0.02)
        nn.init.normal_(self.up_w, mean=0.0, std=0.02)
        nn.init.normal_(self.down_w, mean=0.0, std=0.01)

    def forward_chunks(self, h_chunks, expert_ids, expert_weights):
        N_c, C, D = h_chunks.shape
        x = self.norm(h_chunks)
        order = torch.argsort(expert_ids)
        e_sorted = expert_ids.index_select(0, order)
        x_sorted = x.index_select(0, order).reshape(N_c * C, D)
        w_sorted = expert_weights.index_select(0, order).to(x.dtype).view(N_c, 1, 1)
        gmm = getattr(F, 'grouped_mm', None) or getattr(torch, '_grouped_mm', None)
        use_bf16 = torch.is_autocast_enabled() and torch.get_autocast_dtype('cuda') == torch.bfloat16
        if gmm is not None and x_sorted.is_cuda and (x_sorted.dtype == torch.bfloat16 or use_bf16) and (C % 8 == 0):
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
    def forward_single_buf(self, h, buf_gate, buf_up, buf_down, weight_scalar: float = 0.7):
        x = self.norm(h)
        he = F.silu(x @ buf_gate.to(x.dtype)) * (x @ buf_up.to(x.dtype))
        return (he @ buf_down.to(x.dtype)) * weight_scalar


class _Layer0SigmoidRouterWrap(nn.Module):
    """DeepSeek-V3 式 Sigmoid + 无辅助损失偏置负载均衡的提前半块路由器（C=32, Lookahead=16）。"""

    def __init__(self, block: nn.Module, router_norm: RMSNormSimple, router: nn.Linear,
                 chunk_size: int, lookahead: int, ctx_ref: dict):
        super().__init__()
        self.block = block
        self.router_norm = router_norm
        self.router = router
        self.C = int(chunk_size)
        self.LA = int(lookahead)
        self.register_buffer('router_bias', torch.zeros(router.out_features, dtype=torch.float32))
        self.__dict__['_ctx_ref'] = ctx_ref

    def forward(self, hidden_states, *args, **kwargs):
        outputs = self.block(hidden_states, *args, **kwargs)
        ctx = self._ctx_ref
        if ctx.get('mode') == 'train_or_full':
            h = outputs[0]                                           # (B, T, D)
            B, T, D = h.shape
            n_full = T // self.C
            if n_full >= 2:
                has_tail = (T > n_full * self.C)
                n_routed = (n_full - 1) + (1 if has_tail else 0)
                r_pos = [m * self.C - self.LA for m in range(1, 1 + n_routed)]
                h_r = self.router_norm(h[:, r_pos, :])
                scores = torch.sigmoid(self.router(h_r).float())     # (B, n_routed, E) ∈ (0, 1)，与 E 无关！
                # 用带偏置分数选 top-1 专家，用无偏 sigmoid 分数做专家输出门控（O(1) 量级，零 1/E 衰减！）
                top_e = (scores + self.router_bias.view(1, 1, -1)).argmax(dim=-1)
                top_w = scores.gather(-1, top_e.unsqueeze(-1)).squeeze(-1)
                E = scores.shape[-1]
                f_frac = F.one_hot(top_e.reshape(-1), num_classes=E).float().mean(dim=0)
                ctx['top_e'] = top_e
                ctx['top_w'] = top_w
                ctx['n_full'] = n_full
                ctx['has_tail'] = has_tail
                ctx['expert_counts'] = f_frac.detach()
                ctx['mean_gate'] = float(top_w.detach().mean().item())
            else:
                ctx['top_e'] = None
        return outputs

    @torch.no_grad()
    def update_balance_bias(self, bias_lr: float = 0.005):
        """DeepSeek-V3 Aux-Loss-Free 负载均衡：在梯度更新之外轻调 router_bias，零梯度污染主干。"""
        f_frac = self._ctx_ref.get('expert_counts')
        if f_frac is None:
            return
        target = 1.0 / float(self.router_bias.numel())
        err = target - f_frac.to(self.router_bias.device)
        self.router_bias.add_(err.sign() * bias_lr).clamp_(-4.0, 4.0)


class _LayerMacroWrapV2(nn.Module):
    def __init__(self, block: nn.Module, expert_layer: MacroExpertLayerV2, layer_slot: int,
                 chunk_size: int, ctx_ref: dict):
        super().__init__()
        self.block = block
        self.expert_layer = expert_layer
        self.layer_slot = int(layer_slot)
        self.C = int(chunk_size)
        self.__dict__['_ctx_ref'] = ctx_ref

    def forward(self, hidden_states, *args, **kwargs):
        outputs = self.block(hidden_states, *args, **kwargs)
        ctx = self._ctx_ref
        mode = ctx.get('mode')
        if mode == 'train_or_full' and ctx.get('top_e') is not None:
            h = outputs[0]
            B, T, D = h.shape
            C = self.C
            n_full = ctx['n_full']
            has_tail = ctx['has_tail']
            top_e, top_w = ctx['top_e'], ctx['top_w']
            # Chunk 0 走固定冷启专家 0（门控 0.5，零未来泄露，使 Chunk 0 也与后续块同 FLOPs/同尺度）
            e0 = torch.zeros((B,), dtype=torch.long, device=h.device)
            w0 = torch.full((B,), 0.5, dtype=torch.float32, device=h.device)
            pieces = [h[:, :C, :] + self.expert_layer.forward_chunks(h[:, :C, :], e0, w0)]
            if n_full >= 2:
                h_mid = h[:, C:n_full * C, :].reshape(B * (n_full - 1), C, D)
                e_mid = top_e[:, :n_full - 1].reshape(-1)
                w_mid = top_w[:, :n_full - 1].reshape(-1)
                add_mid = self.expert_layer.forward_chunks(h_mid, e_mid, w_mid).view(B, (n_full - 1) * C, D)
                pieces.append(h[:, C:n_full * C, :] + add_mid)
            if has_tail:
                h_tail = h[:, n_full * C:, :]
                add_tail = self.expert_layer.forward_chunks(h_tail, top_e[:, -1], top_w[:, -1])
                pieces.append(h_tail + add_tail)
            outputs = (torch.cat(pieces, dim=1),) + outputs[1:]
        elif mode == 'ssd_double_buf' and ctx.get('active_buf') is not None:
            h = outputs[0]
            bg, bu, bd = ctx['active_buf'][self.layer_slot]
            w_s = ctx.get('active_weight', 0.7)
            outputs = (h + self.expert_layer.forward_single_buf(h, bg, bu, bd, w_s),) + outputs[1:]
        return outputs


def _shrink_layer_mlp_to(layer, new_inter: int, init_seed: int):
    """将 GatedDeltaNetBlock.mlp（SwiGLU）替换为更窄的常驻共享 FFN（inter=new_inter），使共享+大专家总 FLOPs 与纯 GM-6 持平。"""
    from fla.modules import GatedMLP
    cfg = layer.mlp
    hidden = cfg.gate_proj.in_features
    with torch.random.fork_rng():
        torch.manual_seed(init_seed)
        new_mlp = GatedMLP(hidden_size=hidden, hidden_ratio=None, intermediate_size=new_inter, hidden_act='swish')
        for p in new_mlp.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
    layer.mlp = new_mlp


class GDNCMMoEV2Wrapper(nn.Module):
    """OpenASH-SSD 阶段二 v2：等 FLOPs 拆分 FFN（Layer 1..4 共享 1024 + 大专家 1024）+ DeepSeek-V3 式 Sigmoid 无辅助损失偏置路由。
    num_experts=0 时为完整纯 GM-6（inter=2016，105.95M），作为同 FLOPs 基线。"""

    def __init__(self, num_experts: int = 0, shared_inter: int = 1024, expert_inter: int = 1024,
                 chunk_size: int = 32, lookahead: int = 16, init_seed: int = 2024, alloc_experts: bool = True):
        super().__init__()
        torch.manual_seed(init_seed)
        self.model = build_gdn_ptr()
        self.num_experts = int(num_experts)
        self.shared_inter = int(shared_inter)
        self.expert_inter = int(expert_inter)
        self.chunk_size = int(chunk_size)
        self.lookahead = int(lookahead)
        self._cm_ctx = {'mode': 'off', 'top_e': None, 'top_w': None, 'active_buf': None,
                        'active_weight': 0.7, 'expert_counts': None, 'mean_gate': 0.5}
        self.expert_layers = []
        self.router_wrap = None
        if self.num_experts > 0:
            layers = self.model.model.layers
            # Layer 1..4 常驻 FFN 从 2016 拆分为 1024 常驻共享 + 1024 SSD 大专家（总活跃宽度 2048 ≈ 纯 GM-6 的 2016！）
            for slot, li in enumerate((1, 2, 3, 4)):
                _shrink_layer_mlp_to(layers[li], self.shared_inter, init_seed + 4100 + li)
            with torch.random.fork_rng():
                torch.manual_seed(init_seed + 5051)
                r_norm = RMSNormSimple(768)
                router = nn.Linear(768, self.num_experts, bias=False)
                nn.init.normal_(router.weight, mean=0.0, std=0.02)
                self.router_wrap = _Layer0SigmoidRouterWrap(layers[0], r_norm, router, self.chunk_size, self.lookahead, self._cm_ctx)
                layers[0] = self.router_wrap
                for slot, li in enumerate((1, 2, 3, 4)):
                    el = MacroExpertLayerV2(self.num_experts if alloc_experts else 1, 768, self.expert_inter)
                    layers[li] = _LayerMacroWrapV2(layers[li], el, slot, self.chunk_size, self._cm_ctx)
                    self.expert_layers.append(el)

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def active_params(self):
        if self.num_experts == 0:
            return self.total_params
        # 活跃参数 = 总参数 − (E−1) 个非活跃大专家的参数
        return self.total_params - (self.num_experts - 1) * 4 * 3 * 768 * self.expert_inter

    @property
    def single_expert_bytes_bf16(self):
        return 4 * 3 * 768 * self.expert_inter * 2

    def update_balance_bias(self, bias_lr: float = 0.005):
        if self.router_wrap is not None:
            self.router_wrap.update_balance_bias(bias_lr=bias_lr)

    def forward_loss(self, ids, targets, fused_ce=True, **_):
        labels = torch.cat([targets[:, -1:], targets[:, :-1]], dim=1)
        self._cm_ctx['mode'] = 'train_or_full' if self.num_experts > 0 else 'off'
        self._cm_ctx['top_e'] = None
        try:
            out = self.model(input_ids=ids, labels=labels, mem_ids=ids)
            return out.loss, None                                    # Aux-Loss-Free：零辅助损失污染主干！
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
