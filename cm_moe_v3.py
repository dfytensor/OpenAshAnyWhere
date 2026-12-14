# -*- coding: utf-8 -*-
"""cm_moe_v3.py — OpenASH-SSD 阶段二 v3：等 FLOPs 拆分 FFN + Top-1 有界门控 w = 1 + 0.25·tanh(logit) + DeepSeek-V3 式无辅助损失偏置负载均衡。

两个前代版本的教训（均为实测）：
  v1（cm_moe.py）：专家输出乘 softmax 概率 w ≈ 1/E，E=64 时专家信号被压小 64 倍，并与 Switch aux_loss 互搏。
  v2（cm_moe_v2.py）：专家输出乘独立的 sigmoid 门控，LM 梯度把门控一路推到 0（E=4 收尾 0.029，E=16 跌到 0.004），
                     专家被关死，模型退化成 1024 宽共享 FFN 的窄骨干，cm2_4 比基线差 +3.76%。
v3：Top-1 有界门控 w = 1 + r·tanh(logit_e)，r = 0.25 → w ∈ [0.75, 1.25]。
  - 与 E 无关、在构造上不可能把专家关死（w ≥ 0.75）；
  - 门控对 logit 可微，路由器拿到真实 LM 梯度（学会挑「输出能降低 loss」的专家）；
     （纯归一化 Top-1「w ≡ 1」不可微，路由器会永远停在随机初始化——DeepSeek-V3 的归一化路由靠 top-8 的相对权重才有梯度。）
  - 负载均衡由步后更新的 router_bias 承担（Aux-Loss-Free）。
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_gdn_mem import build_gdn_ptr
from cm_moe import RMSNormSimple, AsyncChunkExpertStreamer           # noqa: F401  (AsyncChunkExpertStreamer 复用)
from cm_moe_v2 import MacroExpertLayerV2, _shrink_layer_mlp_to


class _Layer0Top1RouterWrap(nn.Module):
    """Top-1 路由 + 有界门控 w = 1 + gate_range·tanh(logit_e) ∈ [1−r, 1+r] + DeepSeek-V3 式步后 router_bias 均衡。
    提前半块（C=32, Lookahead=16）。为什么不是归一化 Top-1（w ≡ 1）：argmax 不可微，w ≡ 1 时路由器收不到任何梯度、
    永远停在随机初始化（DeepSeek-V3 的归一化路由靠 top-8 的相对权重才有梯度）。有界门控既给路由器真实梯度，
    又在构造上杜绝 v2 的「门控关死专家」（v2 的 sigmoid 门控是独立的，可全部趋于 0；这里 w ≥ 1−r）。"""

    def __init__(self, block, router_norm, router, chunk_size, lookahead, ctx_ref, gate_range: float = 0.25):
        super().__init__()
        self.block = block
        self.router_norm = router_norm
        self.router = router
        self.C = int(chunk_size)
        self.LA = int(lookahead)
        self.gate_range = float(gate_range)
        self.register_buffer('router_bias', torch.zeros(router.out_features, dtype=torch.float32))
        self.__dict__['_ctx_ref'] = ctx_ref

    def forward(self, hidden_states, *args, **kwargs):
        outputs = self.block(hidden_states, *args, **kwargs)
        ctx = self._ctx_ref
        if ctx.get('mode') == 'train_or_full':
            h = outputs[0]
            B, T, D = h.shape
            n_full = T // self.C
            if n_full >= 2:
                has_tail = (T > n_full * self.C)
                n_routed = (n_full - 1) + (1 if has_tail else 0)
                r_pos = [m * self.C - self.LA for m in range(1, 1 + n_routed)]
                h_r = self.router_norm(h[:, r_pos, :])
                fr = ctx.get('force_route')                             # 调试钩子：固定路由做逐位因果核验
                if fr is not None:
                    top_e, top_w = fr
                else:
                    logits = self.router(h_r).float()                   # (B, n_routed, E)
                    top_e = (logits + self.router_bias.view(1, 1, -1)).argmax(dim=-1)
                    top_w = 1.0 + self.gate_range * torch.tanh(logits.gather(-1, top_e.unsqueeze(-1)).squeeze(-1))
                    # router z-loss（ST-MoE / Switch 的标准做法）：防止 logit 随训练无限增长、tanh 饱和后饿死路由器梯度
                    ctx['z_loss'] = torch.logsumexp(logits, dim=-1).pow(2).mean()
                E = self.router.out_features
                f_frac = F.one_hot(top_e.reshape(-1), num_classes=E).float().mean(dim=0)
                ctx['top_e'] = top_e
                ctx['top_w'] = top_w
                ctx['n_full'] = n_full
                ctx['has_tail'] = has_tail
                ctx['expert_counts'] = f_frac.detach()
                ctx['mean_gate'] = float(top_w.detach().mean().item())
                ctx['gate_min'] = float(top_w.detach().min().item())
                ctx['gate_max'] = float(top_w.detach().max().item())
            else:
                ctx['top_e'] = None
        return outputs

    @torch.no_grad()
    def update_balance_bias(self, bias_lr: float = 0.005):
        f_frac = self._ctx_ref.get('expert_counts')
        if f_frac is None:
            return
        target = 1.0 / float(self.router_bias.numel())
        err = target - f_frac.to(self.router_bias.device)
        self.router_bias.add_(err.sign() * bias_lr).clamp_(-4.0, 4.0)


class _LayerMacroWrapV3(nn.Module):
    def __init__(self, block, expert_layer, layer_slot, chunk_size, ctx_ref):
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
            ones_b = torch.ones((B,), dtype=torch.float32, device=h.device)
            pieces = [h[:, :C, :] + self.expert_layer.forward_chunks(h[:, :C, :], torch.zeros((B,), dtype=torch.long, device=h.device), ones_b)]
            if n_full >= 2:
                h_mid = h[:, C:n_full * C, :].reshape(B * (n_full - 1), C, D)
                e_mid = top_e[:, :n_full - 1].reshape(-1)
                w_mid = top_w[:, :n_full - 1].reshape(-1)
                add_mid = self.expert_layer.forward_chunks(h_mid, e_mid, w_mid).view(B, (n_full - 1) * C, D)
                pieces.append(h[:, C:n_full * C, :] + add_mid)
            if has_tail:
                h_tail = h[:, n_full * C:, :]
                pieces.append(h_tail + self.expert_layer.forward_chunks(h_tail, top_e[:, -1], top_w[:, -1]))
            outputs = (torch.cat(pieces, dim=1),) + outputs[1:]
        elif mode == 'ssd_double_buf' and ctx.get('active_buf') is not None:
            h = outputs[0]
            bg, bu, bd = ctx['active_buf'][self.layer_slot]
            outputs = (h + self.expert_layer.forward_single_buf(h, bg, bu, bd, ctx.get('active_weight', 1.0)),) + outputs[1:]
        return outputs


class GDNCMMoEV3Wrapper(nn.Module):
    """v3：等 FLOPs 拆分（1024 共享 + 1024 SSD 大专家）+ Top-1 有界门控 w ∈ [0.75, 1.25] + Aux-Loss-Free 偏置均衡。"""

    def __init__(self, num_experts=0, shared_inter=1024, expert_inter=1024, chunk_size=32, lookahead=16,
                 init_seed=2024, alloc_experts=True, gate_range=0.25, z_coef=1e-3):
        super().__init__()
        torch.manual_seed(init_seed)
        self.model = build_gdn_ptr()
        self.num_experts = int(num_experts)
        self.shared_inter = int(shared_inter)
        self.expert_inter = int(expert_inter)
        self.chunk_size = int(chunk_size)
        self.lookahead = int(lookahead)
        self.z_coef = float(z_coef)
        self._cm_ctx = {'mode': 'off', 'top_e': None, 'top_w': None, 'active_buf': None,
                        'expert_counts': None, 'mean_gate': 1.0, 'z_loss': None, 'force_route': None}
        self.expert_layers = []
        self.router_wrap = None
        if self.num_experts > 0:
            layers = self.model.model.layers
            for li in (1, 2, 3, 4):
                _shrink_layer_mlp_to(layers[li], self.shared_inter, init_seed + 4100 + li)
            with torch.random.fork_rng():
                torch.manual_seed(init_seed + 5051)
                r_norm = RMSNormSimple(768)
                router = nn.Linear(768, self.num_experts, bias=False)
                nn.init.normal_(router.weight, mean=0.0, std=0.02)
                self.router_wrap = _Layer0Top1RouterWrap(layers[0], r_norm, router, self.chunk_size, self.lookahead,
                                                         self._cm_ctx, gate_range=gate_range)
                layers[0] = self.router_wrap
                for slot, li in enumerate((1, 2, 3, 4)):
                    el = MacroExpertLayerV2(self.num_experts if alloc_experts else 1, 768, self.expert_inter)
                    layers[li] = _LayerMacroWrapV3(layers[li], el, slot, self.chunk_size, self._cm_ctx)
                    self.expert_layers.append(el)

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def active_params(self):
        if self.num_experts == 0:
            return self.total_params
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
        self._cm_ctx['z_loss'] = None
        try:
            out = self.model(input_ids=ids, labels=labels, mem_ids=ids)
            loss = out.loss
            z = self._cm_ctx.get('z_loss')
            if self.training and z is not None:
                loss = loss + self.z_coef * z
            return loss, None
        finally:
            self._cm_ctx['mode'] = 'off'
            self._cm_ctx['top_e'] = None
            self._cm_ctx['top_w'] = None

    def _stash_route(self):
        """调试开关 keep_route 打开时，在清空前保留最后一次路由（供逐位因果核验与诊断使用）。"""
        c = self._cm_ctx
        if c.get('keep_route') and c.get('top_e') is not None:
            c['last_route'] = (c['top_e'].detach().clone(), c['top_w'].detach().clone())

    @torch.no_grad()
    def forward(self, x, state=None, pos_offset=0):
        self._cm_ctx['mode'] = 'train_or_full' if self.num_experts > 0 else 'off'
        self._cm_ctx['top_e'] = None
        try:
            return self.model(input_ids=x, mem_ids=x).logits, None
        finally:
            self._stash_route()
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
