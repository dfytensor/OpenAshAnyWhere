# -*- coding: utf-8 -*-
"""baseline_gdn_mem.py — GM-1（2026-12-08）：官方 FLA GatedDeltaNet 的主干 + OpenASH 的 MEM 头（恒等键的永久转移表）作为旁路。

动机（REPORT「❌ FAIR-1 判读」）：公平配方下官方 GDN 的 LM 比 OpenASH 最好的 dmk@160k 好 9%–16%，而 OpenASH 的召回优势对
公平配方的 GDN 仍然成立（dmk@160k +0.312，dy@80k +0.285，都是 5/5）。OpenASH 在 LM 上落后的结构原因（推断）是主记忆只写身份
（v = k̂）、内容寻址的状态只有 GDN 的 1/21。这里反过来：主干整个用 GDN（LM 与速度都继承），只把被验证有效的召回机制
——MEM 头：键 = 身份码本的前 96 维 + 160 维学习扩展、L2 归一化、v = k̂、不衰减、β = 1、键前移一位写入、查询 = 当前键——
作为旁路装在每一层的注意力输出上。

与 OpenASH（dy）里的 MEM 头逐项对应：键的构成、归一化、g = 0、β = 1、移位写入、查询 = 键、逐头读出矩阵（256 → 96，std 0.02）、
读出直接进残差（这里 3 × 96 = 288 维落在残差流的前 288 维上，out_proj 初始化成这 288 维的恒等映射，其余为零）。
不同之处：五层共用一张 64 维的码本（dy 是每层一张；共用是为了给 FFN 留参数），没有逐头的 β 缩放（dy 的初值是 0.982）。
GDN 主干本身的代码路径一个字不动（FLA 的块、归一化、MLP、初始化），只是在 block.attn 外面套了一层。

接口与 train_ab.build() 对齐：build('gdnm') → FlaMemWrapper.forward_loss(ids, targets) -> (loss, None)。
等规模：FFN 的 intermediate_size 调到总参数 ≤ GDN 的 106,293,052（见 build_gdn_mem）。
状态携带的增量解码没有做（评测都是整段前向；FlaLMWrapper.forward 本来就不带状态）。
"""
import math

import torch
import torch.nn as nn

from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM, GatedDeltaNetModel
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

VOC = 23004
GDN_PARAMS = 106_293_052


class MemHeads(nn.Module):
    """MEM 头 × 3：键宽 256（96 维身份 + 160 维学习扩展），读出 3 × 96。forward(x, ids)：x 是送进注意力的归一化输入。"""

    def __init__(self, hidden_size, codebook, heads=3, kv_dim=256, id_dim=96, rank=64, read_norm=False, identity_share=None):
        super().__init__()
        self.heads, self.kv_dim, self.id_dim = heads, kv_dim, id_dim
        self.__dict__['_codebook'] = codebook                 # 共用的码本：只是引用，不登记成子模块（参数归模型顶层所有）
        self.c_proj = nn.Linear(rank, heads * id_dim, bias=False)
        self.k_extra = nn.Linear(hidden_size, heads * (kv_dim - id_dim), bias=False)
        self.W_out = nn.Parameter(torch.randn(heads, kv_dim, id_dim) * 0.02)
        self.out_proj = nn.Linear(heads * id_dim, hidden_size, bias=False)
        # GM-2：读出按 OpenASH 的 _kv_out 口径归一化（逐 token、逐 lane 在头维上 RMS，再乘逐 lane 的门，初值 1）。
        #   gm（GM-1）没有这一步：读出 = einsum(o, W_out[std 0.02]) 直接进残差，训练结束时只有 GDN 注意力输出的 5%–9%。
        self.read_norm = bool(read_norm)
        if self.read_norm:
            self.gate = nn.Parameter(torch.ones(id_dim))
        # GM-3：键里身份段（码本）的能量占比。None = 不约束（gm / gm2：两段拼接后一起归一化，训练结束时身份段只占
        #   0.5%–1.5% 的能量，键几乎完全是对隐藏态的投影）；设成 0.5 = 两段各自归一化后按 sqrt(占比) 拼接，
        #   身份段恰占一半——键一半是「这是哪个 token」，一半是「它在什么上下文里」。三通道里这个占比是 2%–10%。
        self.identity_share = None if identity_share is None else float(identity_share)

    def keys(self, x, ids):
        B, S, _ = x.shape
        H, K, D = self.heads, self.kv_dim, self.id_dim
        c = self.c_proj(self._codebook(ids)).view(B, S, H, D)
        kx = self.k_extra(x).view(B, S, H, K - D)
        if self.identity_share is None:
            k = torch.cat([c, kx], dim=-1)
        else:
            a = math.sqrt(self.identity_share)
            c = c.float() / (c.float().norm(dim=-1, keepdim=True) + 1e-6) * a
            kx = kx.float() / (kx.float().norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(1.0 - self.identity_share)
            k = torch.cat([c, kx], dim=-1)
        return k / (k.norm(dim=-1, keepdim=True) + 1e-6)

    def forward(self, x, ids):
        B, S, _ = x.shape
        H, K, D = self.heads, self.kv_dim, self.id_dim
        k = self.keys(x, ids)
        if torch.is_autocast_enabled():
            k = k.to(torch.get_autocast_dtype('cuda'))
        k_shift = torch.cat([k[:, :1], k[:, :-1]], dim=1)     # 键前移一位：序列首位置写自己的键
        g = x.new_zeros((B, S, H), dtype=torch.float32)
        beta = torch.ones((B, S, H), dtype=torch.float32, device=x.device)
        o, _ = chunk_gated_delta_rule(q=k, k=k_shift, v=k, g=g, beta=beta,
                                      initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
        out = torch.einsum('bshd,hde->bshe', o, self.W_out.to(o.dtype))      # (B,S,H,D)
        if self.read_norm:
            r = out.float()
            r = r * r.pow(2).mean(dim=2, keepdim=True).add(1e-6).rsqrt()   # 与 _kv_out 同式：fp32 里算，再转回
            out = r.to(o.dtype) * self.gate.to(o.dtype).view(1, 1, 1, -1)
        return self.out_proj(out.reshape(B, S, H * D))

    def init_like_openash(self, rank=64, hidden_size=768):
        """FLA 的 post_init 会把所有 Linear 初始化成 N(0, 0.02)，那会让身份段在键里几乎占不到分量（输出 std 只有学习扩展段的 1%）。
        这里按 OpenASH 的口径重置：c_proj N(0, r^-0.5)（输出 std 0.02）、k_extra 用 Linear 的默认初始化、W_out N(0, 0.02)、
        out_proj 把 3 × 96 维恒等地送到残差流的前 288 维。"""
        nn.init.normal_(self.c_proj.weight, mean=0.0, std=rank ** -0.5)
        self.k_extra.reset_parameters()
        nn.init.normal_(self.W_out, mean=0.0, std=0.02)
        with torch.no_grad():
            self.out_proj.weight.zero_()
            self.out_proj.weight[:self.heads * self.id_dim].copy_(torch.eye(self.heads * self.id_dim))


class GDNWithMem(nn.Module):
    """套在 block.attn 外面：先走 GDN 原来的 mixer，再把 MEM 头的读出加到注意力输出上（进残差之前）。"""

    def __init__(self, attn, mem):
        super().__init__()
        self.attn, self.mem = attn, mem

    def forward(self, hidden_states, attention_mask=None, past_key_values=None, use_cache=False, output_attentions=False, **kwargs):
        ids = kwargs.pop('mem_ids', None)
        out = self.attn(hidden_states=hidden_states, attention_mask=attention_mask, past_key_values=past_key_values,
                        use_cache=use_cache, output_attentions=output_attentions, **kwargs)
        hidden, attentions, cache = out[0], out[1], out[2]
        if ids is not None and not getattr(self, 'mem_off', False):   # mem_off：测试用，旁路整个关掉
            hidden = hidden + self.mem(hidden_states, ids)
        return hidden, attentions, cache


class GatedDeltaNetMemModel(GatedDeltaNetModel):
    def __init__(self, config: GatedDeltaNetConfig, mem_rank: int = 64, mem_heads: int = 3, mem_kv: int = 256, mem_id: int = 96,
                 mem_read_norm: bool = False, mem_identity_share=None):
        super().__init__(config)
        self.codebook = nn.Embedding(config.vocab_size, mem_rank)
        for layer in self.layers:
            layer.attn = GDNWithMem(layer.attn, MemHeads(config.hidden_size, self.codebook, mem_heads, mem_kv, mem_id, mem_rank,
                                                          read_norm=mem_read_norm, identity_share=mem_identity_share))
        self.post_init()
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.02)
        for layer in self.layers:
            layer.attn.mem.init_like_openash(mem_rank, config.hidden_size)


class GatedDeltaNetMemForCausalLM(GatedDeltaNetForCausalLM):
    def __init__(self, config, mem_read_norm: bool = False, mem_identity_share=None):
        super().__init__(config)
        self.model = GatedDeltaNetMemModel(config, mem_read_norm=mem_read_norm, mem_identity_share=mem_identity_share)
        self.post_init()


class FlaMemWrapper(nn.Module):
    """与 baseline_fla.FlaLMWrapper 相同的接口，只多做一件事：把 token id 作为 mem_ids 传给模型（MEM 头的键要用）。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward_loss(self, ids, targets, fused_ce=True, **_):
        labels = torch.cat([targets[:, -1:], targets[:, :-1]], dim=1)
        out = self.model(input_ids=ids, labels=labels, mem_ids=ids)
        return out.loss, None

    @torch.no_grad()
    def forward(self, x, state=None, pos_offset=0):
        return self.model(input_ids=x, mem_ids=x).logits, None


def build_gdn_mem(intermediate_size=None, layers=5, read_norm=False, identity_share=None):
    """等规模：先按 GDN 的默认 FFN 建一次数参数，再把 intermediate_size 调到总参数 ≤ GDN（向下取 32 的倍数）。
    read_norm=False 是 gm（GM-1，arch gdnm）；read_norm=True 是 GM-2（arch gdnm2）；
    再加 identity_share=0.5 是 GM-3（arch gdnm3，键里身份段恰占一半能量；参数与 GM-2 相同）。"""
    def build(inter):
        cfg = GatedDeltaNetConfig(vocab_size=VOC, hidden_size=768, num_hidden_layers=layers, intermediate_size=inter)
        return GatedDeltaNetMemForCausalLM(cfg, mem_read_norm=read_norm, mem_identity_share=identity_share)
    if intermediate_size is None:
        base = build(2048)
        per = sum(p.numel() for n, p in base.named_parameters() if '.mlp.' in n) // layers
        total = sum(p.numel() for p in base.parameters())
        inter = int(2048 * (1 - (total - GDN_PARAMS) / (per * layers)) // 32 * 32)
        del base
    else:
        inter = intermediate_size
    m = build(inter)
    n = sum(p.numel() for p in m.parameters())
    assert n <= GDN_PARAMS, 'gdnm has %d params, more than GDN (%d)' % (n, GDN_PARAMS)
    return m


class ESTHeads(nn.Module):
    """GM-5（2026-12-12）：带精确标签校验的 n-gram EST 旁路（est_table.slot_lookup_tagged）。
    用 GDN 已有的词嵌入查 pred_id（覆盖 100% 词表，避免冷启动稀疏梯度）→ est_in (768→d_est) → RMSNorm → 零初始化 est_Ws (d_est→768)。
    查无此条（hit=False）时读出严格为 0；第 0 步 est_Ws=0，旁路贡献严格为 0。"""

    def __init__(self, hidden_size, embeddings, d_est=96, ngrams=(2, 3)):
        super().__init__()
        self.hidden_size = hidden_size
        self.d_est = d_est
        self.ngrams = tuple(ngrams)
        self.__dict__['_embeddings'] = embeddings                # 引用顶层词嵌入，不重复登记参数
        self.est_in = nn.Linear(hidden_size, d_est, bias=False)
        self.est_Ws = nn.ParameterList([nn.Parameter(torch.zeros(d_est, hidden_size)) for _ in self.ngrams])

    def init_est(self):
        nn.init.normal_(self.est_in.weight, mean=0.0, std=self.hidden_size ** -0.5)
        with torch.no_grad():
            for w in self.est_Ws:
                w.zero_()

    def forward(self, est_hits):
        acc = None
        for (hit, pid), W in zip(est_hits, self.est_Ws):
            e = self._embeddings(pid.clamp(min=0))
            r = self.est_in(e).float() * hit.unsqueeze(-1).float()
            r = r * r.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
            add = torch.matmul(r, W.to(r.dtype))
            acc = add if acc is None else (acc + add)
        return acc


class GDNWithEST(nn.Module):
    """套在 block.attn 外面：先走 GDN 原来的 mixer，再把 EST 旁路加到注意力输出上（进残差之前）。"""

    def __init__(self, attn, est):
        super().__init__()
        self.attn, self.est = attn, est

    def forward(self, hidden_states, attention_mask=None, past_key_values=None, use_cache=False, output_attentions=False, **kwargs):
        kwargs.pop('mem_ids', None)
        est_hits = kwargs.pop('est_hits', None)
        out = self.attn(hidden_states=hidden_states, attention_mask=attention_mask, past_key_values=past_key_values,
                        use_cache=use_cache, output_attentions=output_attentions, **kwargs)
        hidden, attentions, cache = out[0], out[1], out[2]
        if est_hits is not None and not getattr(self, 'est_off', False):
            hidden = hidden + self.est(est_hits).to(hidden.dtype)
        return hidden, attentions, cache


class GatedDeltaNetESTModel(GatedDeltaNetModel):
    """GM-5：官方 GDN 主干 + 全网共享的带精确标签校验双头 EST（2-gram + 3-gram，各 A 槽位，状态仅 384 KB；不带线性 MEM 旁路）。"""

    def __init__(self, config: GatedDeltaNetConfig, est_slots: int = 16384, est_ngrams=(2, 3), est_dim: int = 96):
        super().__init__(config)
        self.est_slots = int(est_slots)
        self.est_ngrams = tuple(est_ngrams)
        for layer in self.layers:
            layer.attn = GDNWithEST(layer.attn, ESTHeads(config.hidden_size, self.embeddings, d_est=est_dim, ngrams=self.est_ngrams))
        self.post_init()
        for layer in self.layers:
            layer.attn.est.init_est()

    def forward(self, input_ids=None, **kwargs):
        kwargs.pop('mem_ids', None)
        est_hits = kwargs.pop('est_hits', None)
        if est_hits is None and input_ids is not None:
            import est_table as _est
            est_hits = [_est.slot_lookup_tagged(input_ids, None, self.est_slots, ngram=ng, need_state=False)[:2]
                        for ng in self.est_ngrams]
        return super().forward(input_ids=input_ids, est_hits=est_hits, **kwargs)


class GatedDeltaNetESTForCausalLM(GatedDeltaNetForCausalLM):
    def __init__(self, config, est_slots: int = 16384, est_ngrams=(2, 3), est_dim: int = 96):
        super().__init__(config)
        self.model = GatedDeltaNetESTModel(config, est_slots=est_slots, est_ngrams=est_ngrams, est_dim=est_dim)
        self.post_init()
        for layer in self.model.layers:
            layer.attn.est.init_est()


def build_gdn_est(intermediate_size=None, layers=5, est_slots=16384, est_ngrams=(2, 3), est_dim=96):
    """GM-5（arch gdnm5）：GDN 主干 + 带精确标签校验的双头 EST（2g+3g，各 16384 槽位），等规模 ≤ GDN 106,293,052。"""
    def build(inter):
        cfg = GatedDeltaNetConfig(vocab_size=VOC, hidden_size=768, num_hidden_layers=layers, intermediate_size=inter)
        return GatedDeltaNetESTForCausalLM(cfg, est_slots=est_slots, est_ngrams=est_ngrams, est_dim=est_dim)
    if intermediate_size is None:
        base = build(2048)
        per = sum(p.numel() for n, p in base.named_parameters() if '.mlp.' in n) // layers
        total = sum(p.numel() for p in base.parameters())
        inter = int(2048 * (1 - (total - GDN_PARAMS) / (per * layers)) // 32 * 32)
        del base
        while True:
            m = build(inter)
            if sum(p.numel() for p in m.parameters()) <= GDN_PARAMS:
                return m
            del m
            inter -= 32
    m = build(intermediate_size)
    n = sum(p.numel() for p in m.parameters())
    assert n <= GDN_PARAMS, 'gdn_est has %d params, more than GDN (%d)' % (n, GDN_PARAMS)
    return m


if __name__ == '__main__':
    torch.manual_seed(2024)
    m = build_gdn_mem()
    n = sum(p.numel() for p in m.parameters())
    grp = {}
    for name, p in m.named_parameters():
        key = ('GDN 主干·mixer' if '.attn.attn.' in name else 'MEM 头' if '.attn.mem.' in name else '码本' if 'codebook' in name
               else 'FFN' if '.mlp.' in name else '词嵌入' if 'embeddings' in name else '输出头' if 'lm_head' in name else '其他')
        grp[key] = grp.get(key, 0) + p.numel()
    print('gdnm：%s 参数（GDN 的 %.1f%%）| intermediate_size %d | %s' % (
        f'{n:,}', n / GDN_PARAMS * 100, m.config.intermediate_size,
        ' | '.join('%s %s' % (k, f'{v:,}') for k, v in sorted(grp.items(), key=lambda x: -x[1]))))
