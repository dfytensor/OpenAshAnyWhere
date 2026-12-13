import time
import math
import contextlib
import os

import torch
import torch.nn.functional as F
from torch import nn, optim

try:
    import triton_ops as tops
except ImportError:
    tops = None

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    FLA_GDN_OK = True
except ImportError:
    chunk_gated_delta_rule = None
    FLA_GDN_OK = False

# v5.3-TF（2026-12-05）：训练热路径上三条逐元素链的 Triton 融合（DecoderLayer 的 RMSNorm、KV 读出的门控输出级、
#   FeedForward 的 silu(gate)*up）。默认关闭 = 与此前全部 run 逐位一致；OPENASH_TRITON_FUSE=1 时启用 fused_norm_ops.py。
_TRITON_FUSE = os.environ.get('OPENASH_TRITON_FUSE', '0') == '1'
if _TRITON_FUSE:
    import fused_norm_ops as _fused
    import fla_pack as _fpack        # v5.4-FP：FLA 输入打包
# v5.4-FP：FLA 输入打包的融合内核，随 OPENASH_TRITON_FUSE 一起启用；设 OPENASH_TRITON_FUSE_FLAPACK=0 可单独关闭（测试用）
_FUSE_FLAPACK = os.environ.get('OPENASH_TRITON_FUSE_FLAPACK', '1') == '1'

# v5.3-CEB：交叉熵反向的 bf16 路径（默认关闭 = 与此前全部 run 逐位一致）。见 patch_ce_bwd.py。
_CE_BF16_BWD = os.environ.get('OPENASH_CE_BF16_BWD', '0') == '1'
_CE_BWD_CHUNK = int(os.environ.get('OPENASH_CE_BWD_CHUNK', '1024'))
# v5.5-FB（2026-12-06）：主记忆送进 FLA 的 q / k / v 改用 bf16（与侧记忆、FLA 官方 GDN 层同一精度制度）。默认关闭 = 与此前
#   全部 run 逐位一致；OPENASH_FLA_BF16_IN=1 时启用。依据见 REPORT「诊断：dmk 的训练步为什么比 GDN 慢 2.6 倍」：状态内核
#   的工作量 dmk 与 GDN 相同，慢 2.5 倍只因为这里以 fp32 送入（同形状 bf16 入单独计时 102.4 → 40.9 ms）。
#   只改 FLA 内部的输入精度：FLA 的输出 o 与终状态照旧转回 fp32，下游（读出、混合、输出门）的数值路径不变；g 与 β 仍是 fp32。
_FLA_BF16_IN = os.environ.get('OPENASH_FLA_BF16_IN', '0') == '1'
# v5.5-CG（2026-12-06）：交叉熵反向的三个矩阵乘改成真的 bf16。v5.3-CEB 的注释说「两个大矩阵乘在 bf16 下做」，但在 dmk 上
#   保存下来的 x 是 fp32 残差流，weight.to(x.dtype) 把权重转回了 fp32，三个矩阵乘实际是 fp32 kernel。本开关只在
#   OPENASH_CE_BF16_BWD=1 时生效；默认关闭 = CEB 的既有数值逐位不变。
_CE_BF16_GEMM = os.environ.get('OPENASH_CE_BF16_GEMM', '0') == '1'
# v5.6-TF2（2026-12-07）：第三批融合（fused_hot_ops.py）：主记忆的「aux 读出混合」与输出级（_kv_out + 侧记忆读出相加 + 与 out_l 相加）
#   各融成一个前向 kernel + 一个反向 kernel；每层 8 个 Linear 共用一次 bf16 输入转换；交叉熵的逐行归约各融成一个 kernel。
#   默认关闭 = 此前所有配置逐位不变；OPENASH_TRITON_FUSE2=1 时启用，设计上与上面四个开关同时开（它依赖主记忆的 o 是 bf16）。
# v5.6-TF3（2026-12-07）：第四批——衰减最大值扫描的反向重写（fused_decay_ops.py，由 triton_ops.py 调用）+ MoE 全选中快路径
#   （见 MoEFeedForward）。默认关闭 = 此前所有配置逐位不变；OPENASH_TRITON_FUSE3=1 时启用，设计上与上面五个开关同时开。
#   只差 fp32 末位。
_FUSE3 = os.environ.get('OPENASH_TRITON_FUSE3', '0') == '1'
_TRITON_FUSE2 = os.environ.get('OPENASH_TRITON_FUSE2', '0') == '1'
if _TRITON_FUSE2:
    import fused_hot_ops as _fused2
# v5.6-TF4（2026-12-08）：第五批——交叉熵不再把 bf16 的 logits 拷成 fp32（逐行 kernel 直接读 bf16，v5.6-TF4a），并把前向算出的
#   bf16 logits 留给反向（v5.6-TF4b，省掉反向里按 4096 分块的重算）。默认关闭 = 此前所有配置逐位不变；设计上在
#   OPENASH_CE_BF16_BWD=1 + OPENASH_CE_BF16_GEMM=1 + OPENASH_TRITON_FUSE2=1 之上启用。前向逐位不变（bf16 → fp32 的读入是精确的）；
#   反向用的 logits 从「反向重算」变成「前向算的」，只可能差 bf16 末位。多占 N × 词表 × 2 字节显存（12288 行约 0.57 GB）。
_TRITON_FUSE4 = os.environ.get('OPENASH_TRITON_FUSE4', '0') == '1'
# v5.6-TF5（2026-12-08）：第五批胶水融合（fused_glue_ops.py）：短卷积块（卷积 + silu + 门 + 残差，conv_block）。
#   默认关闭 = 此前所有配置逐位不变；OPENASH_TRITON_FUSE5=1 时启用，设计上在 TF3 / TF4 之上。
#   只差 fp32 末位（单元测试：前向相对差 2e-8）；卷积权重的梯度不再经过 bf16 舍入——eager 路径里卷积跑在 bf16 上，
#   权重梯度先被舍成 bf16 再转回 fp32，融合内核给的是 fp32 的和（test_fused_glue_ops.py 验证了前者恰是后者的 bf16 舍入）。
#   同批试过的 MoE 加权求和融合（moe2_mix）数值逐位相同但每步 +0.2 ms，没有接入模型。
_FUSE5 = os.environ.get('OPENASH_TRITON_FUSE5', '0') == '1'
if _FUSE5:
    import fused_glue_ops as _fused5
_FUSE5_CONV = True       # 运行时可切，只为同进程 A/B 计时（test_tf5_speed.py）
# 读出免转换（见 _pure_bf16）逐位不变，不需要开关；留这个变量只为同进程 A/B 计时（test_tf4_speed.py 在运行时切换）。
_PURE_SKIP = True


def _pure_bf16(att):
    """pure_read 路径上，FLA 输出的 o 在 autocast 下的唯一消费者是 einsum(o, W_out_state)——autocast 会把两边的输入都转成 bf16，
    所以先 o.float() 再被转回 bf16 是一次无损的往返。满足这些条件时跳过它，数值逐位不变（hash_dy_step 验证）。"""
    return (_PURE_SKIP and att.pure_read and not att.kv_ogate and not (att.kv_v_dim is not None and att.kv_v_dim > att.kv_dh)
            and att.kv_dh > att.d_head and torch.is_autocast_enabled())


def _use_fused(x):
    return _TRITON_FUSE and _fused.TRITON_OK and x.is_cuda


def _fused_available(x):
    return tops is not None and tops.TRITON_OK and x.is_cuda


class FactorizedEmbedding(torch.nn.Module):
    """v5.3EF: em = E(voc,R) @ P(R,dim)——因子化省参（R=192 省 ~13.1M）。
    暴露 .weight 属性返回物化矩阵，保持 EmLinear `em.weight[lo:hi]` 切片契约不变；
    padding_idx=0 行置零（与原 nn.Embedding(padding_idx=0) 一致）。"""

    def __init__(self, voc_size, rank, out_dim, padding_idx=0):
        super().__init__()
        self.E = torch.nn.Embedding(voc_size, rank)
        self.P = torch.nn.Linear(rank, out_dim, bias=False)
        with torch.no_grad():
            self.E.weight[padding_idx].zero_()

    @property
    def weight(self):
        return self.P(self.E.weight)

    def forward(self, x):
        return self.P(self.E(x))


class ReadChannel(torch.nn.Module):
    """v5.3RF: 回看通道（O(1) 逐字回访窗）——固定 512 token 环形窗 + 轻量读注意力（2头×64）。
    设计哲学（用户）：人类工作记忆有限但可以"返回去看"——原始 token 的逐字环形记录 +
    当前 token 的按需查阅，全部 O(1)。零初始化门 = 恒等启动（训练自主决定启用幅度）。
    训练路径（T≤512）：对自身前缀的因果小注意力；解码路径：ring 携带投影 k/v 滚动窗。
    参数 ~0.39M/层。"""

    def __init__(self, dim, n_head=2, d_head=64, window=512):
        super().__init__()
        self.window = window
        self.n_head = n_head
        self.d_head = d_head
        self.W_q = torch.nn.Linear(dim, n_head * d_head, bias=False)
        self.W_k = torch.nn.Linear(dim, n_head * d_head, bias=False)
        self.W_v = torch.nn.Linear(dim, n_head * d_head, bias=False)
        self.W_o = torch.nn.Linear(n_head * d_head, dim, bias=False)
        self.gate = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, ring=None):
        """x (B,T,D)；ring=None（训练：对自身前缀因果注意）或 (k,v) 各 (B,R,n*d)（解码）。
        返回 (x_out, new_ring)。"""
        B, T, D = x.shape
        q = self.W_q(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        if ring is None:
            k = self.W_k(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
            v = self.W_v(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
            att = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
            att = att.masked_fill(mask, float('-inf'))
            o = torch.matmul(torch.softmax(att, -1), v)
            new_ring = (k.transpose(1, 2).reshape(B, T, -1)[:, -self.window:],
                        v.transpose(1, 2).reshape(B, T, -1)[:, -self.window:])
        else:
            rk, rv = ring
            rk = rk.view(B, -1, self.n_head, self.d_head).transpose(1, 2)
            rv = rv.view(B, -1, self.n_head, self.d_head).transpose(1, 2)
            kt = self.W_k(x).view(B, 1, self.n_head, self.d_head).transpose(1, 2)
            vt = self.W_v(x).view(B, 1, self.n_head, self.d_head).transpose(1, 2)
            att = torch.matmul(q, torch.cat([rk, kt], 2).transpose(-2, -1)) / (self.d_head ** 0.5)
            o = torch.matmul(torch.softmax(att, -1), torch.cat([rv, vt], 2))
            new_ring = (torch.cat([rk.transpose(1, 2).reshape(B, -1, self.n_head * self.d_head),
                                   kt.transpose(1, 2).reshape(B, 1, -1)], 1)[:, -self.window:],
                        torch.cat([rv.transpose(1, 2).reshape(B, -1, self.n_head * self.d_head),
                                   vt.transpose(1, 2).reshape(B, 1, -1)], 1)[:, -self.window:])
        o = o.transpose(1, 2).reshape(B, T, -1)
        return x + self.gate * self.W_o(o), new_ring


class _PosCodeLookup(torch.autograd.Function):
    """v5.3DMP（2026-12-05）：位置码本查表——前向与 F.embedding 逐位相同（checkpoint 格式不变）；
    反向用 float64 的 one-hot 矩阵乘做固定顺序的累加。
    背景：nn.Embedding 的 CUDA 反向对"同一行被多个样本命中"的贡献用原子加累加，顺序不定
    （位置码本的每一行被 32 个序列各命中一次），使续训后该参数有末位差异（实测每层 1–9 个元素、≤ 3.7e-9）。"""

    @staticmethod
    def forward(ctx, weight, idx):
        ctx.save_for_backward(idx)
        ctx.num_embeddings = weight.shape[0]
        return F.embedding(idx, weight)

    @staticmethod
    def backward(ctx, grad_out):
        (idx,) = ctx.saved_tensors
        ac = torch.autocast('cuda', enabled=False) if grad_out.is_cuda else contextlib.nullcontext()
        with ac:
            onehot = F.one_hot(idx.reshape(-1), ctx.num_embeddings).to(torch.float64)       # (N, P)
            g = grad_out.reshape(-1, grad_out.shape[-1]).to(torch.float64)                 # (N, r)
            gw = (onehot.t() @ g).to(grad_out.dtype)                                       # (P, r)
        return gw, None


class MaxStateSuper(torch.nn.Module):
    """v3 核心：cummax 的输入流 c 来自本层专属词嵌入，不再由 combined 投影产生。

    与 v1/v2 的差异：
    - combined 从 4 路投影减为 3 路 (a=out, b=out1, d=out3)，c 路由 state_em(ids) 查表给出
    - 每层独立 state_em → 每层学到自己的"状态码本"，层间不共享 cummax 输入语义
    - em_scale 可学习缩放：状态幅度可控
    - use_decay=True（v3.1）：归约算子为衰减最大值 e_j = max(γ_j·e_{j-1}, x_j)，
      γ_j = exp(-softplus(c·v+b)) 逐维可学习（输入相关）→ 状态可下降，
      根治纯 cummax 单调不减的长程饱和风险；USE_DECAY=False 时 γ≡1（纯 cummax）
    - use_fused=True 时走 Triton 融合 kernel（训练加速/省显存），否则 eager 回退
    """

    def __init__(self, dim_size, heads, voc_size, model_flag="train", use_fused=True,
                 state_rank=None, use_decay=True,
                 decay_init=(0.001, 0.15), decay_v_std=0.0,
                 kv_channel=False, kv_decay=0.98, kv_norm_keys=False, kv_beta=False,
                 kv_delta=False, kv_dim=None, kv_backend='sum', kv_beta_init=0.0, kv_beta_tok=False,
                 em_ref=None, wkey_em=None, state_split=False, kv_out_gdn=False, mem_heads=2,
                 gdn_core=False, k_extra=32, mem_force=False, asym_delta=False, mem_extra=False,
                 kv_value_proj=False, kv_q_l2norm=False, kv_decay_mod=False, pure_read=False,
                 kv_ogate=False, kv_v_dim=None, dm_state=False, kv_decay_spread=False,
                 kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999, kv_gamma=False,
                 kv_gamma_init=1.0,
                 pos_mod=False, layer_idx=0, num_layers=1,
                 kv_decay_grad=False, dm_gate=False,
                 dm_dynroute=False, dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False, state_pos=False, pos_rows=384, pos_rank=64, lean=False, dm_dim=96, mem_identity_share=None, est_head=None, est_tagged=None):
        super(MaxStateSuper, self).__init__()
        self.heads = heads
        self.d_head = int(dim_size // heads)
        self.kv_dh = kv_dim if kv_dim else self.d_head   # KV 通道头维（瘦身消融用）
        self.kv_backend = kv_backend                     # 'sum'（v3.5s）| 'delta_fla'（v3.6）
        self.model_flag = model_flag
        self.use_fused = use_fused
        # v5.3DX（2026-12-08，LEAN-1）：精简版——不建 ① 衰减最大值通道（衰减扫描 + gen_model + combined 投影 + decay_v/b +
        #   head_linear + alpha1–3），也不建 aux 读出（o_read / o_mix）。身份码本（state_em / state_proj / em_scale）照建，
        #   主记忆的键要用。状态元组的布局不变：① 的状态槽位换成零占位。默认关闭 = 此前所有变体逐位不变。
        assert not lean or (kv_channel and state_split and pure_read and kv_dim is not None), \
            'v5.3DX: lean requires the main memory (kv_channel + state_split + pure_read + kv_dim)'
        self.lean = lean
        self.use_decay = use_decay and not lean
        # v4.2: state 三分化——MEM 头组零衰减永久记忆 + 多位读取（aux 读出混入）
        self.state_split = state_split
        self.mem_heads = mem_heads
        # v4.8: MEM 头组永久存储强制（g=0 + β=1，头组分化核心）
        self.mem_force = mem_force
        # v5.3DYI（2026-12-11）：MEM 头的键里身份段（码本）与学习扩展段各自归一化后按 sqrt(占比) 拼接，身份段恰占
        #   mem_identity_share 的能量（GM-3 的做法搬进 dm 系；dy 里这个占比自然只有 2%–10%）。None = 不约束 = 联合归一化，
        #   此前全部变体逐位不变。只在 MEM 头（头 0..mem_heads-1）上生效，WRITE 头不变。
        assert mem_identity_share is None or (kv_channel and state_split and mem_heads > 0
                                             and kv_dim is not None and kv_dim > int(dim_size // heads)
                                             and 0.0 < mem_identity_share < 1.0), \
            'v5.3DYI: mem_identity_share requires the MEM heads of a wide-key main memory (kv_channel + state_split + kv_dim > d_head)'
        self.mem_identity_share = None if mem_identity_share is None else float(mem_identity_share)
        # v5.3DYE（2026-12-12）：EST 头——精确槽位转移表（est_table.py）。None = 关闭；正整数 A = 槽位数。
        #   动机：12-12 的诊断显示 MEM 头读出的瓶颈是线性叠加的表项互相冲淡；槽位表读出是精确的。
        #   读出经零初始化的 est_W（d_head → dim_size）加进残差：第 0 步与关闭时逐位相同。要求 dm_state + kv_shift（状态走 kv 槽）。
        assert est_head is None or (isinstance(est_head, int) and 0 < est_head <= 1 << 22), \
            'v5.3DYE: est_head must be None or a positive slot count'
        self.est_head = est_head
        if self.est_head is not None:
            assert kv_channel and dm_state and kv_shift, \
                'v5.3DYE: est_head requires the main memory with a side memory and shifted writes (kv_channel + dm_state + kv_shift)'
            self.est_W = nn.Parameter(torch.zeros(self.d_head, dim_size))
        # v5.3DYE2（2026-12-12）：带精确标签校验的双头 EST（est_tagged = (A, ngrams)，例如 (16384, (2, 3))）。
        #   动机：dye 机制读数显示 2-gram A=4096 在非重复片段上误报率 12%–18%（碰撞 + 常见二元组歧义），压低了模型对 EST 的信任；
        #   带标签直接映射表消除碰撞误报，3-gram 把非重复误报压低 10× 到 1.8%，且整网共用表只存 (tag, token_id)（约 0.38 MB 状态）。
        #   各头读出均经零初始化 est_Ws[j]（d_head → dim_size）加进残差：第 0 步与 dy 逐位相同。
        self.est_tagged = est_tagged
        if self.est_tagged is not None:
            assert self.est_head is None, 'v5.3DYE2: cannot enable both est_head and est_tagged'
            assert kv_channel and dm_state and kv_shift, \
                'v5.3DYE2: est_tagged requires the main memory with a side memory and shifted writes (kv_channel + dm_state + kv_shift)'
            A_, ngrams_ = self.est_tagged
            assert isinstance(A_, int) and 0 < A_ <= 1 << 22 and len(ngrams_) >= 1 and all(n in (2, 3) for n in ngrams_), \
                'v5.3DYE2: est_tagged must be (A, (ngram, ...)) with ngram in (2, 3)'
            self.est_Ws = nn.ParameterList([nn.Parameter(torch.zeros(self.d_head, dim_size)) for _ in ngrams_])
        # v4.6: GDN 核心——键宽突破 c 流上限（96 c 流 + 32 学习扩展 = 128），MEM 头组永久化，
        #       per-token β，RMS 直连输出（无 kv_gate 阻断）
        self.gdn_core = gdn_core
        # v5.4: 非对称双组 delta——MEM 组（c 流键，零衰减，β=1）+ WRITE 组（学习键，宽维，per-token β）
        self.asym_delta = asym_delta
        if asym_delta:
            self.mem_heads = 3
            self.write_heads = heads - 3
            self.mem_dim = kv_dim or (dim_size // heads)
            self.write_dim = 128
            theta0 = math.log(math.expm1(-math.log(kv_decay)))
            self.q_mem = nn.Linear(dim_size, self.mem_heads * self.mem_dim, bias=False)
            self.q_write = nn.Linear(dim_size, self.write_heads * self.write_dim, bias=False)
            self.k_write = nn.Linear(dim_size, self.write_heads * self.write_dim, bias=False)
            self.beta_write = nn.Linear(dim_size, self.write_heads, bias=False)
            self.kv_loga_write = nn.Parameter(torch.full((self.write_heads,), theta0))
            self.W_out_write = nn.Parameter(
                torch.randn(self.write_heads, self.write_dim, self.mem_dim) * 0.02)
            self.o_gate_mem = nn.Parameter(torch.ones(self.mem_heads, self.mem_dim))
            self.o_gate_write = nn.Parameter(torch.ones(self.write_heads, self.mem_dim))
        # v5.3M: 专用 MEM 永久组（v53 冠军配方之上的增量隔离）——c 流键 g=0/β=1，专用 q_mem，
        #        输出经 ones-init 门进 MEM 头槽位（前三头）；标准通路完全不动
        self.mem_extra = mem_extra
        if mem_extra:
            self.q_mem = nn.Linear(dim_size, self.mem_heads * self.kv_dh, bias=False)
            self.o_gate_mem = nn.Parameter(torch.ones(self.mem_heads, self.kv_dh))
        self.k_extra = k_extra if gdn_core else 0
        if state_split and not lean:
            self.o_read = nn.Parameter(torch.randn(heads, self.kv_dh, self.kv_dh) * 0.02)
            self.o_mix = nn.Parameter(torch.full((heads,), 4.0))   # sigmoid≈0.98 主读出
        elif state_split:
            self.o_read, self.o_mix = None, None
        # v4.3: GDN 式输出——RMS 归一化 + per-channel 门（通道恒开；门作用于残差通道维 d_head，
        #       kv_dh>d_head 时 o 已先经 W_out_state 压回 d_head）
        self.kv_out_gdn = kv_out_gdn
        if kv_out_gdn:
            self.kv_out_gate = nn.Parameter(torch.ones(self.d_head))
        # v4.6: GDN 核心参数——键扩展投影 + 全宽输出投影（v47 隔离版：β/输出保持 v44 冠军配方）
        if gdn_core:
            kd_full = self.kv_dh + self.k_extra
            self.k_extra_proj = nn.Linear(dim_size, heads * self.k_extra, bias=False)
            self.W_out = nn.Parameter(torch.randn(heads, kd_full, self.kv_dh) * 0.02)
            self.q_proj = nn.Linear(dim_size, heads * kd_full, bias=False)
            self.mem_heads = 3
        assert dim_size % heads == 0, "Dimension size must be divisible by head size."
        # v4.0: combined 投影由 em 变换得到（W = A @ em 切片，与输入嵌入共享梯度）
        self.em_ref = em_ref

        # v3.4: 衰减 KV 记忆通道（query 相关检索），与 max-scan 互补:
        #   S_j = a_j·S_{j-1} + c_j⊗c_j, 读出 r_j = q_j·S_j, k=v=c (状态嵌入自身)
        #   → 检索到相似历史 token 即取回其嵌入 (归纳头行为); gate 零初始化渐进启用
        self.kv_channel = kv_channel
        if kv_channel:
            if not gdn_core:
                self.q_proj = nn.Linear(dim_size, self.heads * self.kv_dh, bias=False)
            # v5.3W: kv_dh > d_head 时，o (…,kv_dh) 经逐头 W_out_state 压回 d_head 进残差
            #        （解封状态容量——GDN 内窥：其 delta 状态 786K/层 vs 我们 74K/层，10.7×）
            if self.kv_dh > self.d_head:
                self.W_out_state = nn.Parameter(
                    torch.randn(heads, self.kv_dh, self.d_head) * 0.02)
                # v5.3W: 宽键的学习扩展段（c 流身份 96 + 学习内容 96 = 192）
                self.k_extra_proj = nn.Linear(
                    dim_size, self.heads * (self.kv_dh - self.d_head), bias=False)
            theta0 = math.log(math.expm1(-math.log(kv_decay)))
            self.kv_decay_spread = kv_decay_spread
            # 三者互斥：深度分级先验 > 逐头散布 > 常数。
            # 修复（2026-11-28）：2026-11-22 的 kv_decay_grad 补丁把 else 接到了 if kv_decay_grad 上，
            #   导致 kv_decay_spread=True 且未开 decay_grad 的变体，其散布初始化被常数初始化静默覆盖。
            if kv_decay_grad:
                # v5.3DMG: 深度分级衰减先验——GDN 40k 实测配方（L0 1.4tok → L4 16.1tok 的
                #        深度梯度；我方全层平坦 3.7tok 是利用曲线/2048 差距的主嫌）。
                #        半衰期逐层几何爬升 1.5→12 tok，头上再乘相对散布；零参数零 FLOPs
                hl = 1.5 * (12.0 / 1.5) ** (layer_idx / max(1, num_layers - 1))
                g_center = math.log(2.0) / hl
                fac = torch.linspace(0.5, 2.5, heads)
                self.kv_loga = nn.Parameter(torch.log(torch.expm1(g_center * fac)))
            elif kv_decay_spread:
                # v5.3DM: 逐头多尺度衰减初始化——γ 对数均匀散布 [γ_lo, γ_hi]；
                #        kv_loga_h = softplus_inv(-log γ_h) = log(expm1(-log γ_h))（正域公式）
                g_hi = -math.log(kv_decay_spread_hi)
                g_lo = -math.log(kv_decay_spread_lo)
                self.kv_loga = nn.Parameter(
                    torch.log(torch.expm1(torch.linspace(g_hi, g_lo, heads))))
            else:
                self.kv_loga = nn.Parameter(torch.full((heads,), theta0))
            self.kv_gate = nn.Parameter(torch.tensor(0.0))
            self.kv_norm_keys = kv_norm_keys   # k̂ L2 归一化（检索锐化，DeltaNet 惯例）
            self.kv_delta = kv_delta           # delta-rule 写入（重复键精确覆盖）
            self.kv_beta = nn.Parameter(torch.ones(heads)) if kv_beta else None
            # v3.6/v3.9: delta 写入（写入强度 β 可学习；FLA kernel 与自研分块共用）
            if self.kv_backend in ('delta_fla', 'delta_chunk'):
                self.kv_beta_fla = nn.Parameter(torch.full((heads,), kv_beta_init))
                # v3.8: GDN 式 per-token β = sigmoid(w_h·k̂_t + b_h)
                # W 零初始化 → 起点等价常数 β=sigmoid(2.0)≈0.88，训练中学习 token 依赖的写入强度
                self.kv_beta_tok = kv_beta_tok
                if kv_beta_tok:
                    self.kv_beta_w = nn.Parameter(torch.zeros(heads, self.kv_dh))
                    self.kv_beta_b = nn.Parameter(torch.full((heads,), 2.0))
                # v5.3V: 独立 value 投影（非对称写入）——kv_delta 时代 v=k̂ 对称外积只能存
                #        token 身份 payload；GDN/DeltaNet 的 v 为独立学习投影（内容 payload）。
                #        该差异从未被隔离对照过，是配对召回差距的头号嫌疑。
                self.kv_value_proj = nn.Linear(dim_size, self.heads * self.kv_dh, bias=False) \
                    if kv_value_proj else None
                # v5.3Q: 检索 query L2 归一化（GDN 的 use_qk_l2norm_in_kernel=True 语义）——
                #        我们归一化 k 但从不归一化 q；读出锐度随位置漂移的嫌疑
                self.kv_q_l2norm = kv_q_l2norm
                # v5.3OG: GDN 输出级复刻——逐头 RMS over kv_dh + o_norm 权重 + sigmoid 输入门
                #        （我们原 RMS 跨头轴 + 静态门；GDN 为 per-head RMS + 输入相关 sigmoid 门）
                self.kv_ogate = kv_ogate
                if kv_ogate:
                    self.o_norm_w = nn.Parameter(torch.ones(self.kv_dh))
                    self.kv_g_proj = nn.Linear(dim_size, self.heads * self.kv_dh, bias=False)
                # v5.3V384: 值侧扩展——v_extra 投影 + W_v 读出压缩（V>kv_dh 时启用）
                self.kv_v_dim = kv_v_dim
                if kv_v_dim is not None and kv_v_dim > self.kv_dh:
                    self.v_extra_proj = nn.Linear(
                        dim_size, self.heads * (kv_v_dim - self.kv_dh), bias=False)
                    self.W_v = nn.Parameter(
                        torch.randn(self.heads, kv_v_dim, self.d_head) * 0.02)
                # v5.3DM: DMDA 侧记忆——GDN 几何迷你复刻（4头×96 纯学习 k/q/v + 独立 delta
                #        状态 + 独立读出），与身份记忆并列；逐头路由门（零初始化）决定混合比。
                #        内容寻址 payload 为多步 CoT 的中间量提供专用内容寻址存储。
                self.dm_state = dm_state
                # v5.3 移位写入开关（默认关闭）：dm_shift=侧记忆、kv_shift=主记忆 MEM 头
                self.dm_shift = bool(dm_shift) and bool(dm_state)
                self.kv_shift = bool(kv_shift)
                # v5.3DMP（2026-12-05）：状态位置码本——位置像 token 身份一样走 state_em 这条路进入状态通道。
                #   每层自己的低秩码本 state_pos_em(pos→r) @ state_pos_proj(r→d)；索引钳到训练长度（pos_rows−1），
                #   没有未训练的行。初始化与 state_em / state_proj 同口径（输出 std 0.02）。
                self.state_pos = bool(state_pos)
                if self.state_pos:
                    self.pos_rows = int(pos_rows)
                    self.state_pos_em = nn.Embedding(self.pos_rows, int(pos_rank))
                    nn.init.normal_(self.state_pos_em.weight, mean=0.0, std=0.02)
                    self.state_pos_proj = nn.Linear(int(pos_rank), dim_size, bias=False)
                    nn.init.normal_(self.state_pos_proj.weight, mean=0.0, std=int(pos_rank) ** -0.5)
                    self.pos_scale = nn.Parameter(torch.tensor(1.0))
                if dm_state:
                    self.dm_heads = dm_heads   # dm_heads 可配置（2026-11-30）；默认 4，与此前全部 checkpoint 逐位一致
                    self.dm_dim = int(dm_dim)                # 默认 96 = 此前全部变体；v5.6-SM（2026-12-09）：侧记忆升级时可加大（256）
                    self.dm_k = nn.Linear(dim_size, self.dm_heads * self.dm_dim, bias=False)
                    self.dm_q = nn.Linear(dim_size, self.dm_heads * self.dm_dim, bias=False)
                    self.dm_v = nn.Linear(dim_size, self.dm_heads * self.dm_dim, bias=False)
                    self.dm_beta = nn.Parameter(torch.zeros(self.dm_heads))
                    self.dm_beta_w = nn.Parameter(torch.zeros(self.dm_heads, dim_size))
                    self.dm_o = nn.Linear(self.dm_heads * self.dm_dim, self.d_head * self.heads,
                                          bias=False)
                    self.dm_route = nn.Parameter(torch.zeros(self.heads))  # 逐头路由门
                    # v5.3DML（Loom 读端口移植）：侧记忆→主头的读端口由静态逐头标量改为逐 token 门控
                    #        route = σ(dm_route_h + x·w_h)；w 零初始化 ⇒ 起点与静态路由逐位等价
                    self.dm_dynroute = dm_dynroute
                    if dm_dynroute:
                        self.dm_route_w = nn.Parameter(torch.zeros(self.heads, dim_size))
                    # v5.3DMQ：侧记忆 query L2 归一化（GDN 的 use_qk_l2norm_in_kernel 语义；与 k 同口径）
                    self.dm_qnorm = dm_qnorm
                    self.dm_norm_g = nn.Parameter(torch.ones(self.dm_dim))
                    # v5.3DMS: 侧记忆门控——GDN 式输入调制衰减 g = -exp(A_log)·softplus(a_proj(x)+dt_bias)。
                    #        侧记忆本就是 GDN 几何却无衰减（纯 delta 永不遗忘→长程外推失败的贡献者）；
                    #        给它 GDN 的外推机制。a_proj 零初始化→起点=静态逐头衰减；头间半衰期散布
                    self.dm_gate = dm_gate
                    # v5.3DMH: dm_gate 可为 bool（全门控）或 int（前 n 个头门控，其余永久纯 delta）
                    #        ——门控头管外推、永久头管召回的混合侧记忆；掩码非持久化
                    if dm_gate:
                        n_g = self.dm_heads if isinstance(dm_gate, bool) else int(dm_gate)
                        self.dm_n_gated = max(0, min(self.dm_heads, n_g))
                        self.register_buffer('dm_gmask', torch.tensor(
                            [1.0] * self.dm_n_gated + [0.0] * (self.dm_heads - self.dm_n_gated)),
                            persistent=False)
                        # 头间半衰期散布初值（69/231/1386/13863 tok）；头数 > 4 时按同一模式循环
                        gam = torch.tensor([0.99, 0.997, 0.9995, 0.99995]).repeat(
                            (self.dm_heads + 3) // 4)[:self.dm_heads]
                        self.dm_A_log = nn.Parameter(torch.log(-torch.log(gam)))
                        self.dm_dt_bias = nn.Parameter(torch.full((self.dm_heads,), 0.5413))
                        self.dm_a_proj = nn.Linear(dim_size, self.dm_heads, bias=False)
                        with torch.no_grad():
                            self.dm_a_proj.weight.zero_()
                # v5.3GW: KV 读出幅值旋钮（γ_kv，逐层可学习标量 init 1.0 = 恒等启动）——
                #        DMDA-2x 伪影信号的受控检验：若训练自主漂向 ~2× 则振幅偏好坐实，
                #        若停在 1.0 则 2x 伪影收益非幅度机制。每层 +1 参数。
                self.kv_gamma_on = kv_gamma
                self.kv_gamma = nn.Parameter(torch.full((1,), kv_gamma_init)) if kv_gamma else None
                # v5.3DMEP: 位置条件化递推调制——E1 动态权重机制的 e_t 轴移植。
                #        循环算子（β 写入强度 / g 衰减）逐位置查表偏移（零初始化=恒等启动）；
        #        与 v53g（内容条件衰减，失败）正交：这里是步身份条件。每层 2×2048×8。
                self.pos_mod = pos_mod
                if pos_mod:
                    self.beta_pos_table = nn.Parameter(torch.zeros(2048, heads))
                    self.decay_pos_table = nn.Parameter(torch.zeros(2048, heads))
                # v5.3G: 输入调制衰减（GDN 的 a_proj/dt_bias 语义隔离）——静态逐头衰减改为
                #        g_t = -exp(kv_loga)·softplus(a_proj(x_t)+dt_bias)；a_proj 零初始化 +
                #        dt_bias=softplus⁻¹(1) → 起点等价当前静态衰减，训练中学习逐 token 调制
                self.kv_decay_mod = kv_decay_mod
                if kv_decay_mod:
                    self.kv_a_proj = nn.Linear(dim_size, heads, bias=False)
                    with torch.no_grad():
                        self.kv_a_proj.weight.zero_()
                    self.kv_dt_bias = nn.Parameter(torch.full((heads,), 0.5413))

        # v1/v2 为 4 路投影；v3 中 c 路改由 state_em 查表提供，故只需 3 路
        self.pure_read = pure_read
        if lean:
            self.combined = None
        elif em_ref is not None:
            self.combined = EmLinear(3 * dim_size, em_ref, 0, dim_size)
        else:
            self.combined = nn.Linear(dim_size, 3 * dim_size, bias=False)

        # 衰减参数（v3.1）：γ = exp(-softplus(c·v + b))，逐维、输入相关
        # 多尺度初始化：初始 γ 逐维 log 均匀散布；v3.2 扩展范围引入慢通道
        # （γ≈0.9999 → 半衰期 ~6931 tok，远程逐字记忆载体）
        if use_decay and not lean:
            s_lo, s_hi = decay_init
            bias = torch.log(torch.expm1(torch.linspace(s_lo, s_hi, dim_size)))
            self.decay_v = nn.Parameter(torch.randn(dim_size) * decay_v_std)
            self.decay_b = nn.Parameter(bias)
        else:
            self.decay_v = None
            self.decay_b = None

        # 每层专属嵌入：查表输出直接作为 torch.cummax(c, dim=2) 的输入
        # state_rank: 低秩分解 E(voc, r) @ P(r, dim)。稠密嵌入梯度 [voc, dim] 在 12 层
        # 85M 配置下约占 846MB，低秩后降至 ~72MB。输出方差保持 0.02：
        # std(E)=0.02, std(P)=r^-0.5 → std(c)=sqrt(r·0.02²·1/r)=0.02
        self.state_proj = None
        if state_rank:
            self.state_em = nn.Embedding(voc_size, state_rank)
            self.state_proj = nn.Linear(state_rank, dim_size, bias=False)
            nn.init.normal_(self.state_em.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.state_proj.weight, mean=0.0, std=state_rank ** -0.5)
        else:
            # 用 0.02 方差初始化：c 是单调 max 累积器，初值过大会提前饱和
            self.state_em = nn.Embedding(voc_size, dim_size)
            nn.init.normal_(self.state_em.weight, mean=0.0, std=0.02)

        # 状态幅度可学习缩放
        self.em_scale = nn.Parameter(torch.tensor(1.0))

        if lean:
            self.alpha1 = self.alpha2 = self.alpha3 = None
            self.head_linear = None
        else:
            self.alpha1 = torch.nn.Parameter(torch.tensor(0.5))
            self.alpha2 = torch.nn.Parameter(torch.tensor(0.5))
            self.alpha3 = torch.nn.Parameter(torch.tensor(0.5))

            self.head_linear = torch.nn.Linear(heads * 5, heads, bias=False)

        # v4.1: token-id 查表驱动的 rank-1 权重调制通路（state_em 模式搬到值通路）
        #   combined_out_t += iw_gate · a_t · <w2, x_t>，a_t = Pa(wkey_em[ids_t])
        #   门零初始化 → 起点严格等价 v37；通路是否有用由训练决定
        self.wkey_em = wkey_em
        if wkey_em is not None:
            self.iw_Pa = nn.Linear(wkey_em.weight.shape[1], dim_size, bias=False)
            self.iw_w2 = nn.Parameter(torch.randn(dim_size) * 0.02)  # w2≠0：通路有信号；安全性由 gate=0 保证
            self.iw_gate = nn.Parameter(torch.tensor(0.0))

    def _id_share(self, c_tok, kx):
        """v5.3DYI：MEM 头（头 0..mem_heads-1）的键两段各自归一化后按 sqrt(占比) 缩放；其余头原样。关闭时两个输入原样返回。
        c_tok: (B, d_head, S, H) 的身份段来源；kx: (B, S, H, kv_dh − d_head) 的学习扩展段。"""
        s, mh = self.mem_identity_share, self.mem_heads
        if s is None:
            return c_tok, kx
        cf = c_tok[..., :mh].float()
        xf = kx[:, :, :mh].float()
        c_tok = torch.cat([(cf * (math.sqrt(s) / (cf.norm(dim=1, keepdim=True) + 1e-6))).to(c_tok.dtype), c_tok[..., mh:]], dim=-1)
        kx = torch.cat([(xf * (math.sqrt(1.0 - s) / (xf.norm(dim=-1, keepdim=True) + 1e-6))).to(kx.dtype), kx[:, :, mh:]], dim=2)
        return c_tok, kx

    def _est(self, ids, c_tok, est_st):
        """v5.3DYE：EST 头（精确槽位转移表，est_table.py）。值 = 头 0 的 96 维 token 身份码；读出做 RMS 归一（查无此条时为 0）。
        状态 =（表 E、窗口前最后两个 token id），由调用方放进 kv 槽。"""
        import est_table as _est
        b, s = ids.shape
        value = c_tok[:, :, :, 0].permute(0, 2, 1).float()                   # (B, S, d_head)
        if est_st is None:
            E0, p1, p2 = value.new_zeros(b, self.est_head, self.d_head), ids.new_full((b,), -1), ids.new_full((b,), -1)
        else:
            E0, p1, p2 = est_st
        r, E1, (p1, p2) = _est.slot_table(ids, value, E0, p1, p2, self.est_head)
        r = r * r.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        return torch.matmul(r, self.est_W.to(r.dtype)), (E1, p1, p2)

    def _id_code_h0(self, ids):
        """取给定 token id 在本层头 0 的 d_head 维身份码（与 c_tok[:, :, :, 0] 数学相同，用于带标签 EST 查表）。"""
        c_raw = self.state_em(ids)
        if self.state_proj is not None:
            w0 = self.state_proj.weight.view(self.d_head, self.heads, -1)[:, 0, :]
            b0 = None if self.state_proj.bias is None else self.state_proj.bias.view(self.d_head, self.heads)[:, 0]
            c0 = F.linear(c_raw, w0, b0)
        else:
            c0 = c_raw.view(*ids.shape, self.d_head, self.heads)[..., 0]
        return (c0 * self.em_scale).float()

    def _est_tagged(self, est_hits):
        """v5.3DYE2：用顶层共享查表返回的 [(hit, pred_id), ...] 查本层身份码、RMS 归一并经零初始化 est_Ws 投影相加。"""
        acc = None
        for (hit, pid), W in zip(est_hits, self.est_Ws):
            r = self._id_code_h0(pid.clamp(min=0)) * hit.unsqueeze(-1).float()
            r = r * r.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
            add = torch.matmul(r, W.to(r.dtype))
            acc = add if acc is None else (acc + add)
        return acc

    def _kv_out(self, o_p):
        """KV 通道输出进入残差：默认 scalar kv_gate（零初始化渐进启用）；
        v4.3 GDN 式：RMS 归一化 + per-channel 门（通道恒开）。
        v5.3OG: kv_ogate 时输出级由调用方（GDN 输出级）处理，此处纯直通。"""
        if self.kv_ogate:
            return o_p
        if self.kv_out_gdn:
            # 逐 token RMS（仅 heads 维）：与解码侧 S=1 统计口径一致（解码精确性前提）
            rms = o_p.float().pow(2).mean(dim=3, keepdim=True).add_(1e-6).rsqrt().to(o_p.dtype)
            return self.kv_out_gate.view(1, -1, 1, 1).to(o_p.dtype) * o_p * rms
        return self.kv_gate * o_p

    def _kv_out_scaled(self, o_p):
        """v5.3GW: KV 读出 × 逐层可学习幅值 γ_kv（关闭时逐位等价 _kv_out）"""
        o = self._kv_out(o_p)
        if self.kv_gamma_on:
            return self.kv_gamma.to(o.dtype) * o
        return o

    def forward(self, x, ids, state=None, pos_offset=0, est_hits=None):
        b, s, d = x.shape
        # v5.6-TF2：本层 8 个 Linear 共用一次 bf16 输入转换（autocast 下原本每个 Linear 各转一次，反向各自转回再用 add_ 累加）。
        #   开关关闭时 _xs 的每一项就是 x 本身，下面的调用逐位不变。
        if _TRITON_FUSE2 and _fused2.TRITON_OK and x.dtype == torch.float32 and torch.is_autocast_enabled():
            _xs = _fused2.shared_cast(x, 6 if self.lean else 8, torch.get_autocast_dtype('cuda'))   # 视图数 = 实际的消费者数（反向把每个视图的梯度相加）
        else:
            _xs = (x,) * 8
        if self.lean:
            # v5.3DX：精简版没有 ① 衰减最大值通道；本层 6 个 Linear 的共享输入是 _xs[0..5]（q / 键扩展 / 侧记忆 k q v / 侧记忆门）
            _iq, _ik, _idak, _idaq, _idav, _idag = 0, 1, 2, 3, 4, 5
        else:
            _iq, _ik, _idak, _idaq, _idav, _idag = 1, 2, 4, 5, 6, 7
            # 布局 [b, s, 3, d_head, heads] → 各流 permute 为 [b, d_head, s, heads]（heads 连续，利于合并访问）
            combined = self.combined(_xs[0]).view(b, s, 3, self.d_head, self.heads)
            if self.wkey_em is not None:
                # v4.1: token-id 查表 rank-1 权重调制（门零初始化，渐进启用）
                a_t = self.iw_Pa(self.wkey_em(ids))                       # (B,S,D)
                mod = (self.iw_gate * a_t * (x @ self.iw_w2).unsqueeze(-1))  # (B,S,D)
                combined = combined + mod.view(b, s, 1, self.d_head, self.heads)
            out, out1, out3 = combined.unbind(2)

            out = out.permute(0, 2, 1, 3)
            out1 = out1.permute(0, 2, 1, 3)
            out3 = out3.permute(0, 2, 1, 3)

        # v3 核心：c = 本层嵌入查表结果，直接作为 cummax 的输入流
        c_raw = self.state_em(ids)
        if self.state_proj is not None:
            c_raw = self.state_proj(c_raw)
        c = c_raw.view(b, s, self.d_head, self.heads).permute(0, 2, 1, 3)
        c = c * self.em_scale
        c_tok = c
        # v5.3DMP：状态位置码本——位置码加到 c 上，参与衰减最大值扫描与 gen_model 的内容项；
        #   记忆的键（下方 cc_perm）只用 token 身份 c_tok：键里混入绝对位置会让换位重复的段落对不上转移表。
        if self.state_pos:
            p_idx = torch.arange(pos_offset, pos_offset + s, device=x.device).clamp(max=self.pos_rows - 1).expand(b, s)
            c_pos = self.state_pos_proj(_PosCodeLookup.apply(self.state_pos_em.weight, p_idx)).view(b, s, self.d_head, self.heads).permute(0, 2, 1, 3)
            c = c + c_pos * self.pos_scale

        # e = 衰减最大值扫描（v3.1）
        #   训练: tops.DecayScanFn — 前向 torch 分块扫描，反向纯 torch 仿射前缀扫描
        #         （无 autograd 图；Triton 不可用时回退 decay_ref = autograd 精确反向）
        #   推理: tops._CumMaxFn — Triton 前向，携带状态 O(1) 解码
        dv = self.decay_v if self.use_decay else None
        db = self.decay_b if self.use_decay else None
        # state 载体（v3.5）：tuple (e_state, kv_S) —— max-scan 的 O(1) 向量状态
        # + KV 通道的 O(1) 矩阵状态；兼容旧的纯 e_state 张量传入
        if state is None:
            e_st, s_kv = None, None
        elif isinstance(state, tuple):
            e_st, s_kv = state
        else:
            e_st, s_kv = state, None
        # v5.3M: s_kv 槽位可能是 (S_std, S_mem_extra) 双组打包——标准通路取张量，MEM 状态另存
        S_mem_prev = None
        if self.mem_extra and isinstance(s_kv, tuple):
            s_kv, S_mem_prev = s_kv
        # v5.3DM-decode: 侧记忆状态打包在 kv 槽位 (s_kv, s_dm)——O(1) 解码线程化
        # v5.3DSK/DMK-decode（2026-12-03）：移位写入变体在 kv 槽位多带一位 k_prev = (MEM 头前一位置的键, 侧记忆前一位置的键)，
        #   解码/续块时首位置用前一位置的键写入（与整段路径的移位语义一致）；非移位变体的状态布局不变
        s_dm_prev = None
        k_prev = None
        est_st = None
        if self.dm_state and isinstance(s_kv, tuple):
            if len(s_kv) == 4:
                s_kv, s_dm_prev, k_prev, est_st = s_kv            # v5.3DYE：第 4 个槽位是 EST 头的表状态（只在开了 EST 的模型里出现）
            elif len(s_kv) == 3:
                s_kv, s_dm_prev, k_prev = s_kv
            else:
                s_kv, s_dm_prev = s_kv
        elif (self.kv_shift or self.dm_shift) and isinstance(s_kv, tuple) and not torch.is_tensor(s_kv[1]):
            s_kv, k_prev = s_kv
        s_dm_new = s_dm_prev
        k_prev_new = (k_prev[0] if k_prev is not None else None,
                      k_prev[1] if k_prev is not None else None)
        d_out_dec = None
        qq = None
        if self.kv_channel:
            bx, sx = x.shape[0], x.shape[1]
            if not self.gdn_core:
                qq = self.q_proj(_xs[_iq]).view(bx, sx, self.heads, self.kv_dh).permute(0, 2, 1, 3)
            if self.kv_decay_mod:
                # v5.3G: 输入调制衰减 g_t = -exp(A_log)·softplus(a_proj(x_t)+dt_bias)（逐 token）
                dt = F.softplus(self.kv_a_proj(x).view(bx, sx, self.heads)
                                + self.kv_dt_bias.view(1, 1, -1))
                log_a = (-torch.exp(self.kv_loga).view(1, 1, -1) * dt).permute(0, 2, 1)
            else:
                log_a = (-torch.nn.functional.softplus(self.kv_loga)).view(1, -1, 1).expand(bx, self.heads, sx)
        infer_mode = (not torch.is_grad_enabled()) and _fused_available(c) and self.use_fused
        if self.lean:
            # v5.3DX：① 的状态槽位（每层一个 (d_head, heads) 向量）换成零占位，状态布局不变；本层输出只来自 ② + ③
            _ol_dt = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled() else x.dtype
            e = x.new_zeros((b, self.d_head, 1, self.heads), dtype=_ol_dt)
            out_l = x.new_zeros((b, self.d_head, s, self.heads), dtype=_ol_dt)
        elif infer_mode:
            e = tops._CumMaxFn.apply(c, e_st, dv, db)
            out_l = tops.gen_model_fused(out, out1, c, out3, e,
                                         self.head_linear.weight,
                                         self.alpha1, self.alpha2, self.alpha3)
        else:
            if self.use_decay and getattr(tops, 'TRITON_OK', False):
                e = tops.DecayScanFn.apply(c, e_st, dv, db)
            else:
                e = tops.decay_ref(c, e_st, dv, db)
            if self.use_fused and getattr(tops, 'TRITON_OK', False):
                # v3.0 融合训练路径：gen_model Triton 前向 + eager autograd 反向
                out_l = tops.gen_model_fused(out, out1, c, out3, e,
                                             self.head_linear.weight,
                                             self.alpha1, self.alpha2, self.alpha3)
            else:
                out_l = self.gen_model(out, out1, c, out3, e)
        s_kv_new = None
        if self.asym_delta and FLA_GDN_OK and self.kv_channel:
            # v5.4: 非对称双组 delta（分化后组合管理）
            #   MEM 组（3 头 × 96，c 流键，g=0，β=1）——永久键值存储，永不衰减
            #   WRITE 组（5 头 × 128，学习键，学习衰减，per-token β）——精确写入
            #   布局与战斗验证通路一致：q/k/v (B,S,H,D)、g/beta (B,S,H)，fp32 进 FLA
            bx, sx = b, s
            c_perm = c.permute(0, 3, 2, 1).float()                 # (B,H,S,mem_dim)
            # ---- MEM 组：永久键值存储 ----
            q_m = self.q_mem(x).view(b, sx, self.mem_heads, self.mem_dim).float()
            k_m = c_perm[:, :self.mem_heads].permute(0, 2, 1, 3)   # (B,S,H,mem_dim)
            k_m = k_m / (k_m.norm(dim=-1, keepdim=True) + 1e-6)
            v_m = k_m * self.kv_beta.to(k_m.dtype).view(1, 1, -1, 1)[:, :, :self.mem_heads]
            g_m = x.new_zeros(b, sx, self.mem_heads, dtype=k_m.dtype)
            b_m = torch.ones(b, sx, self.mem_heads, device=x.device, dtype=k_m.dtype)
            S_mem_prev = s_kv[0] if isinstance(s_kv, tuple) else None
            o_mem, S_mem_new = chunk_gated_delta_rule(
                q=q_m, k=k_m, v=v_m, g=g_m, beta=b_m,
                initial_state=S_mem_prev, output_final_state=True,
                use_qk_l2norm_in_kernel=False)
            # ---- WRITE 组：精确写入 ----
            q_w = self.q_write(x).view(b, sx, self.write_heads, self.write_dim).float()
            k_w = self.k_write(x).view(b, sx, self.write_heads, self.write_dim).float()
            k_w = k_w / (k_w.norm(dim=-1, keepdim=True) + 1e-6)
            v_w = k_w                                              # delta 写入 v = k（同标准通路约定）
            g_w = (-torch.nn.functional.softplus(self.kv_loga_write)).view(1, 1, -1)\
                .expand(b, sx, self.write_heads).to(k_w.dtype)
            b_w = torch.sigmoid(self.beta_write(x).float())        # (B,S,H) per-token β
            S_write_prev = s_kv[1] if isinstance(s_kv, tuple) else None
            o_w, S_write_new = chunk_gated_delta_rule(
                q=q_w, k=k_w, v=v_w, g=g_w, beta=b_w.to(k_w.dtype),
                initial_state=S_write_prev, output_final_state=True,
                use_qk_l2norm_in_kernel=False)
            s_kv_new = (S_mem_new, S_write_new)
            # ---- 组合管理：per-group 门控 → 拼接 → (B,d_head,S,H) 加残差（同 v4.2 通路） ----
            o_mem_g = self.o_gate_mem.to(o_mem.dtype).view(1, 1, self.mem_heads, self.mem_dim) * o_mem
            o_write_g = self.o_gate_write.to(o_w.dtype).view(1, 1, self.write_heads, self.mem_dim) \
                * torch.einsum('bshd,hde->bshe', o_w, self.W_out_write.to(o_w.dtype))
            o_all = torch.cat([o_mem_g, o_write_g], dim=2)          # (B,S,8,mem_dim)
            o_p = o_all.permute(0, 3, 1, 2)                         # (B,mem_dim,S,H)
            if self.mem_dim < self.d_head:
                o_p = F.pad(o_p, (0, 0, 0, 0, 0, self.d_head - self.mem_dim))
            out_l = out_l + o_p
            r = None
            out = out_l.transpose(1, 2).contiguous().view(b, s, d)
            if self.kv_channel:
                return out, (e[:, :, -1:], (s_kv_new, s_dm_new) if self.dm_state else s_kv_new)
            return out, e[:, :, -1:]
        if self.gdn_core and FLA_GDN_OK and self.kv_channel:
            # v4.7: 键宽隔离实验——128 维键（96 c 流 + 32 学习扩展），其余保持 v44 冠军配方
            #       （kv_gate 渐进标量门 + per-head 标量 β + MEM 头组 g=0/β=1 强制）
            bx, sx = b, s
            xf = x.float()
            k_x = self.k_extra_proj(xf).view(b, sx, self.heads, self.k_extra).permute(0, 2, 1, 3)
            cc = c.permute(0, 3, 2, 1)[..., :self.kv_dh]
            kk = torch.cat([cc, k_x], dim=-1)
            kk = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
            qq = self.q_proj(x).view(b, sx, self.heads,
                                     self.kv_dh + self.k_extra).permute(0, 2, 1, 3)
            beta_f = torch.sigmoid(self.kv_beta_fla).view(1, 1, -1)\
                .expand(b, sx, self.heads)
            log_a = (-torch.nn.functional.softplus(self.kv_loga)).view(1, -1, 1)\
                .expand(b, self.heads, sx)
            g_f = log_a.permute(0, 2, 1).clone()                # (B,S,H)
            g_f[..., :self.mem_heads] = 0.0                     # MEM 头组零衰减
            beta_f = torch.cat([torch.ones_like(beta_f[..., :self.mem_heads]),
                                beta_f[..., self.mem_heads:]], dim=-1)
            # v4.7 修正：统一 bf16 传入 FLA（GDN 常规用法；fp32 会触发 kkt kernel IMA）
            kd_t = kk.permute(0, 2, 1, 3).to(torch.bfloat16)
            o, s_kv_new = chunk_gated_delta_rule(
                q=qq.permute(0, 2, 1, 3).to(torch.bfloat16), k=kd_t, v=kd_t,
                g=g_f.permute(0, 2, 1).to(torch.bfloat16),
                beta=beta_f.permute(0, 2, 1).to(torch.bfloat16),
                initial_state=s_kv, output_final_state=True,
                use_qk_l2norm_in_kernel=False)
            o_out = torch.einsum('bshd,hde->bshe', o, self.W_out.to(o.dtype))  # (B,S,H,d_head)
            o_p = o_out.permute(0, 3, 1, 2)                       # (B,d_head,S,H)
            out_l = out_l + self._kv_out(o_p)
            r = None
            out = out_l.transpose(1, 2).contiguous().view(b, s, d)
            if self.kv_channel:
                return out, (e[:, :, -1:], (s_kv_new, s_dm_new) if self.dm_state else s_kv_new)
            return out, e[:, :, -1:]
        if qq is not None:
            # v5.4-FP：这一层的 FLA 输入打包能否走融合内核。条件就是 dmk 的配置：归一化键 + 每头 β + 逐 token β 门、
            #   无位置调制、查询不做 L2 归一化、值 = 键、键不比身份窄、log_a 是 fp32、c_tok 是 fp32 或 bf16。不满足则下面的 eager 路径原样执行。
            #   单步增量解码（sx == 1 且带状态）要走下面的 eager 中间量 kk，不经融合内核
            _decode1 = (s_kv is not None and sx == 1) and self.kv_backend in ('delta_fla', 'delta_chunk')
            _pack = (_FUSE_FLAPACK and not _decode1 and _use_fused(c_tok) and self.kv_norm_keys and self.kv_beta is not None and self.kv_beta_tok
                     and not getattr(self, 'pos_mod', False) and not self.kv_q_l2norm
                     and self.kv_value_proj is None
                     and not (self.kv_v_dim is not None and self.kv_v_dim > self.kv_dh)
                     and self.kv_dh >= self.d_head and self.kv_backend == 'delta_fla'
                     and c_tok.dtype in (torch.float32, torch.bfloat16) and log_a.dtype == torch.float32)
            if not _pack:
                cc_perm = c_tok.permute(0, 3, 2, 1)
                if self.kv_dh > self.d_head:
                    # v5.3W: 宽键 = c 流身份(96) + 学习扩展(96)——标准分支 fp32 实现
                    #        （v47 的 concat 在独立 bf16 分支且 IMA；v50 已证标准分支宽键可训）。
                    #        身份半区保留精确自命中（承重墙），学习半区扩内容容量
                    _kx_raw = self.k_extra_proj(x).view(bx, sx, self.heads, self.kv_dh - self.d_head)
                    if self.mem_identity_share is not None:
                        # v5.3DYI：MEM 头的两段各自缩放好再拼接（与下面融合打包路径是同一套数学）
                        _ct, _kx_raw = self._id_share(c_tok, _kx_raw)
                        cc_perm = _ct.permute(0, 3, 2, 1)
                    k_x = _kx_raw.permute(0, 2, 1, 3).float()
                    cc_perm = torch.cat([cc_perm[..., :self.d_head], k_x], dim=-1)
                elif self.kv_dh < self.d_head:
                    cc_perm = cc_perm[..., :self.kv_dh]     # 瘦身：KV 通道用 c 流前 kv_dh 个 lane
                kk = cc_perm
                if self.kv_norm_keys:
                    kk = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
                if self.kv_beta is not None:
                    kk = kk * self.kv_beta.view(1, -1, 1, 1).to(kk.dtype)
            if self.kv_backend in ('delta_fla', 'delta_chunk') and FLA_GDN_OK \
                    and not (s_kv is not None and sx == 1):
                r = None
                if _pack:
                    # v5.4-FP：FLA 输入打包的融合内核（fla_pack.py）——与 else 分支的 eager 路径是同一套数学
                    _sh = bool(self.kv_shift and self.state_split)
                    _mh = self.mem_heads if self.state_split else 0
                    _kp0 = k_prev[0] if (_sh and k_prev is not None and k_prev[0] is not None) else None
                    kx_b = (self.k_extra_proj(_xs[_ik]).view(bx, sx, self.heads, self.kv_dh - self.d_head).permute(0, 2, 1, 3)
                            if self.kv_dh > self.d_head else None)
                    _ct = c_tok
                    if self.mem_identity_share is not None and kx_b is not None:
                        # v5.3DYI：MEM 头的两段在进打包核之前各自缩放好（核内随后的联合归一化对此近似恒等）
                        _ct, kx_b = self._id_share(c_tok, kx_b.permute(0, 2, 1, 3))
                        kx_b = kx_b.permute(0, 2, 1, 3)
                    qq_f, kk_f, vv_f, g_f, beta_f, _klast = _fpack.fla_pack(
                        qq, _ct, kx_b, log_a, self.kv_beta, self.kv_beta_w, self.kv_beta_b, _kp0, _mh, _sh,
                        qkv_dtype=torch.bfloat16 if _FLA_BF16_IN else torch.float32)
                    if _sh:
                        k_prev_new = (_klast, k_prev_new[1])
                else:
                    # ---- v3.6/v3.9：delta-rule 写入（FLA kernel 或自研分块 torch 版）----
                    # 布局：q/k/v (B,S,H,D)、g (B,S,H) log 域、beta (B,S,H)
                    qq_f = qq.permute(0, 2, 1, 3).float()        # (B,S,H,kv_dh)
                    if self.kv_q_l2norm:
                        qq_f = qq_f / (qq_f.norm(dim=-1, keepdim=True) + 1e-6)
                    kk_f = kk.permute(0, 2, 1, 3).float()        # (B,S,H,kv_dh) 归一化键
                    if self.kv_value_proj is not None:
                        vv_f = self.kv_value_proj(x).view(bx, sx, self.heads, self.kv_dh).float()
                    elif self.kv_v_dim is not None and self.kv_v_dim > self.kv_dh:
                        # v5.3V384: 值拼接扩展——v = concat(k̂_256, v_extra_128)，状态 K×[0:256] 块
                        #           保持对称 k̂⊗k̂（承重墙），[256:384] 块为新内容容量；K 顶 kernel 帽 256
                        vex_f = self.v_extra_proj(x).view(bx, sx, self.heads,
                                                          self.kv_v_dim - self.kv_dh).float()
                        vv_f = torch.cat([kk_f.float(), vex_f], dim=-1)
                    else:
                        vv_f = kk_f.float()                      # delta 写入 v = k（旧约定）
                    g_f = log_a.permute(0, 2, 1).float()         # (B,S,H) log 域衰减
                    if getattr(self, 'pos_mod', False):
                        pos_idx = torch.arange(sx, device=x.device)
                        g_f = g_f + self.decay_pos_table[pos_idx].float()[None]
                    if getattr(self, 'kv_beta_tok', False):
                        # v3.8: per-token β（fp32 einsum，kk_f 已归一化）
                        if getattr(self, 'pos_mod', False):
                            pos_idx = torch.arange(sx, device=kk_f.device)
                            beta_f = torch.sigmoid(
                                torch.einsum('bshd,hd->bsh', kk_f, self.kv_beta_w.float())
                                + self.kv_beta_b.view(1, 1, -1).float()
                                + self.beta_pos_table[pos_idx].float()[None])
                        else:
                            beta_f = torch.sigmoid(
                                torch.einsum('bshd,hd->bsh', kk_f, self.kv_beta_w.float())
                                + self.kv_beta_b.view(1, 1, -1).float())
                    else:
                        beta_f = torch.sigmoid(self.kv_beta_fla).view(1, 1, -1)\
                            .expand(bx, sx, self.heads).to(qq_f.dtype)
                    if self.state_split:
                        # v4.2: MEM 头组（0:2）零衰减 + β=1 → 永久键值存储（永不遗忘）
                        mh = self.mem_heads
                        g_f = torch.cat([torch.zeros_like(g_f[..., :mh]), g_f[..., mh:]], dim=-1)
                        beta_f = torch.cat([torch.ones_like(beta_f[..., :mh]), beta_f[..., mh:]], dim=-1)
                        if self.kv_shift:
                            # v5.3DMK: MEM 永久头移位写入——前一位置的键 → 当前 token 的值；其余头与非 MEM 路径不变。
                            #          MEM 头的查询绑定当前位置自己的键（与写入键同源，匹配精确）
                            #          序列首位置（无前一位置）写自己的键；续块时首位置用状态携带的前一位置的键
                            mem_k_last = kk_f[:, -1, :mh]
                            if k_prev is not None and k_prev[0] is not None:
                                first_k = k_prev[0].to(kk_f.dtype).unsqueeze(1)
                            else:
                                first_k = kk_f[:, :1, :mh]
                            k_shift = torch.cat([first_k, kk_f[:, :-1, :mh]], dim=1)
                            qq_f = torch.cat([kk_f[:, :, :mh], qq_f[:, :, mh:]], dim=2)
                            kk_f = torch.cat([k_shift, kk_f[:, :, mh:]], dim=2)
                            k_prev_new = (mem_k_last, k_prev_new[1])
                if self.kv_backend == 'delta_chunk':
                    # v3.9: 自研分块实现（纯 torch，autograd 反向；test_delta_chunk.py 全 PASS）
                    from delta_chunk import chunked_delta_rule
                    o, s_kv_new = chunked_delta_rule(
                        qq_f, kk_f, vv_f, g_f, beta_f,
                        initial_state=s_kv, output_final_state=True)
                else:
                    # v5.5-FB：主记忆的 q / k / v 以 bf16 送入 FLA（默认关闭）。eager 路径在这里显式转；融合打包路径（fla_pack）
                    #   由 qkv_dtype 参数在内核里直接产出 bf16。g 与 β 保持 fp32（FLA 内部的累加和 cumsum 本来就在 fp32 里做）。
                    if _FLA_BF16_IN:
                        q_in, k_in, v_in = qq_f.to(torch.bfloat16), kk_f.to(torch.bfloat16), vv_f.to(torch.bfloat16)
                    else:
                        q_in, k_in, v_in = qq_f, kk_f, vv_f
                    o, s_kv_new = chunk_gated_delta_rule(
                        q=q_in, k=k_in, v=v_in, g=g_f, beta=beta_f,
                        initial_state=s_kv, output_final_state=True,
                        use_qk_l2norm_in_kernel=False)
                    # v5.6-TF2：aux 读出混合融成一个 kernel，o 保持 FLA 输出的 bf16（bf16→fp32→bf16 本来无损）
                    _f2r = (_TRITON_FUSE2 and _FLA_BF16_IN and _fused2.TRITON_OK and o.dtype == torch.bfloat16
                            and self.state_split and not self.pure_read and not self.kv_ogate
                            and self.o_read.shape[-1] == self.kv_dh)
                    if _FLA_BF16_IN and not _f2r and not _pure_bf16(self):
                        o = o.float()                        # 下游（读出、混合、输出门）照旧在 fp32 里算
                # o (B,S,H,kv_dh) → gen_model 布局 (B,d_head,S,H)
                _f2k = False
                if _f2r:
                    o_aux = torch.einsum('bshd,hde->bshe', o, self.o_read.to(o.dtype))
                    o = _fused2.read_mix(o, o_aux, torch.sigmoid(self.o_mix))
                if self.state_split and not self.pure_read and not _f2r:
                    # v4.2: 多位读取——aux 读出（同记忆的不同读取视角），per-head 混合
                    # v5.3R0: pure_read=True 时切除 aux（诊断：模型长训练中主动调低 aux 权重
                    #         0.95→0.88——它想要更纯的主读出；锚定冻结实验亦证明纯主读无害）
                    o_aux = torch.einsum('bshd,hde->bshe', o, self.o_read.to(o.dtype))
                    mix = torch.sigmoid(self.o_mix).view(1, 1, -1, 1).to(o.dtype)
                    o = mix * o + (1 - mix) * o_aux
                if self.kv_ogate:
                    # v5.3OG: GDN 输出级——逐头 RMS over kv_dh + o_norm 权重 + sigmoid 输入门
                    if _use_fused(o):   # v5.3-TF：整条链融成 前向 1 个 + 反向 1 个 kernel（参考实现前向 6 个、反向约 12 个）
                        o = _fused.rms_out_gate(o, self.kv_g_proj(_xs[3]).view(bx, sx, self.heads, self.kv_dh), self.o_norm_w, 1e-6)
                    else:
                        rms = o.float().pow(2).mean(dim=-1, keepdim=True).add_(1e-6).rsqrt()
                        o = o * rms.to(o.dtype) * self.o_norm_w.to(o.dtype).view(1, 1, 1, -1)
                        o = o * torch.sigmoid(self.kv_g_proj(_xs[3]).view(bx, sx, self.heads,
                                                 self.kv_dh)).to(o.dtype)
                if self.kv_v_dim is not None and self.kv_v_dim > self.kv_dh:
                    # v5.3V384: o (B,S,H,V=384) 经 W_v 压回 d_head（值侧扩展读出）
                    o_out = torch.einsum('bshd,hde->bshe', o, self.W_v.to(o.dtype))
                    o_p = o_out.permute(0, 3, 1, 2)               # (B,d_head,S,H)
                elif self.kv_dh > self.d_head:
                    # v5.3W: 状态宽度突破 d_head——逐头 W_out_state 压回 d_head
                    o_out = torch.einsum('bshd,hde->bshe', o, self.W_out_state.to(o.dtype))
                    o_p = o_out.permute(0, 3, 1, 2)               # (B,d_head,S,H)
                    # v5.6-TF2：输出级（_kv_out 的 GDN 式分支 + 与侧记忆读出相加 + 与 out_l 相加）融成一个 kernel，
                    #   直接读 (B,S,H,d_head)、写 (B,d_head,S,H)，省掉 eager 的转置拷贝与十来个逐元素 kernel
                    _f2k = (_TRITON_FUSE2 and _fused2.TRITON_OK and o_out.dtype == torch.bfloat16
                            and self.kv_out_gdn and not self.kv_ogate
                            and not self.kv_gamma_on and self.d_head == o_out.shape[-1]
                            and out_l.is_contiguous() and out_l.dtype in (torch.bfloat16, torch.float32))
                else:
                    o_p = o.permute(0, 3, 1, 2)                   # (B,kv_dh,S,H)
                    if self.kv_dh < self.d_head:
                        o_p = F.pad(o_p, (0, 0, 0, 0, 0, self.d_head - self.kv_dh))
                # v5.3DM 修复: _kv_out 在 dm 分支内统一应用（此处原行曾致双重应用）
                if self.dm_state:
                    # v5.3DM: DMDA 侧记忆——GDN 几何迷你复刻（内容寻址第二记忆）。
                    #        独立 k/q/v + 独立 delta 状态（prefill/评测路径）+ 逐头路由门。
                    #        多步 CoT 的中间量写入内容记忆，按内容命中（v53v 教训的正面利用）。
                    #        v5.3DM.c: chunk_delta_rule 纯 delta 路径（无门控 bf16 最快核）
                    from fla.ops.delta_rule import chunk_delta_rule
                    d_k = self.dm_k(_xs[_idak]).view(bx, sx, self.dm_heads, self.dm_dim).to(torch.bfloat16)
                    d_k = (d_k / (d_k.norm(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
                    d_q = None
                    if self.dm_shift:
                        # v5.3DSK: 移位写入——用前一位置的键写当前 token 的值（上下文 → 下一 token 的转移记忆）；
                        #          查询绑定当前位置自己的键（与写入键同源，匹配精确；dm_q 在此模式下不参与）
                        #          序列首位置写自己的键；续块时首位置用状态携带的前一位置的键
                        d_q = d_k
                        if k_prev is not None and k_prev[1] is not None:
                            first_dk = k_prev[1].to(d_k.dtype).unsqueeze(1)
                        else:
                            first_dk = d_k[:, :1]
                        d_k = torch.cat([first_dk, d_k[:, :-1]], dim=1)
                        k_prev_new = (k_prev_new[0], d_q[:, -1])
                    if d_q is None:
                        d_q = self.dm_q(_xs[_idaq]).view(bx, sx, self.dm_heads, self.dm_dim).to(torch.bfloat16)
                    if self.dm_qnorm:
                        d_q = (d_q / (d_q.norm(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
                    d_v = self.dm_v(_xs[_idav]).view(bx, sx, self.dm_heads, self.dm_dim).to(torch.bfloat16)
                    db = torch.sigmoid(self.dm_beta.view(1, 1, -1)
                                       + torch.einsum('bsd,hd->bsh', x.float(),
                                                      self.dm_beta_w.float())
                                      ).to(torch.bfloat16)
                    if self.dm_gate:
                        # v5.3DMS: GDN 式门控 delta（输入调制衰减）
                        d_g = (-torch.exp(self.dm_A_log.float()).view(1, 1, -1)
                               * torch.nn.functional.softplus(self.dm_a_proj(_xs[_idag]).float()
                                                              + self.dm_dt_bias.float().view(1, 1, -1)))
                        d_g = d_g * self.dm_gmask.view(1, 1, -1)
                        d_o, s_dm_new = chunk_gated_delta_rule(
                            q=d_q, k=d_k, v=d_v, g=d_g.to(torch.bfloat16), beta=db,
                            initial_state=s_dm_prev, output_final_state=True)
                    else:
                        d_o, s_dm_new = chunk_delta_rule(
                            q=d_q, k=d_k, v=d_v, beta=db,
                            initial_state=s_dm_prev, output_final_state=True)
                    d_o = d_o.float() * self.dm_norm_g.to(d_o.dtype).view(1, 1, 1, -1)
                    d_flat = d_o.reshape(bx, sx, self.dm_heads * self.dm_dim)
                    d_out = self.dm_o(d_flat).view(bx, sx, self.heads, self.d_head)
                    if self.dm_dynroute:
                        # v5.3DML: 逐 token 读端口门控
                        d_route = torch.sigmoid(self.dm_route.view(1, 1, -1, 1).float()
                                                + torch.einsum('bsd,hd->bsh', x.float(),
                                                               self.dm_route_w.float()).unsqueeze(-1)
                                                ).to(d_out.dtype)
                    else:
                        d_route = torch.sigmoid(self.dm_route).view(1, 1, -1, 1).to(d_out.dtype)
                    d_out = d_out * d_route
                    if _f2k and d_out.is_contiguous() and d_out.dtype == o_out.dtype and d_out.shape == o_out.shape:
                        out_l = _fused2.gated_rms_out(o_out, self.kv_out_gate, out_l, 1e-6, o2=d_out)
                        o_p = None
                    else:
                        o_p = o_p + d_out.permute(0, 3, 1, 2).to(o_p.dtype)
                        out_l = out_l + self._kv_out_scaled(o_p)
                else:
                    out_l = out_l + self._kv_out_scaled(o_p)
            elif s_kv is not None and sx == 1 and self.kv_backend in ('delta_fla', 'delta_chunk'):
                # 增量单步（O(1) 解码，delta 写入，纯 torch fp32 精确）：
                #   S ← a·S + β·k̂⊗(k̂ − β·(k̂S))；r = q·S·K^−0.5
                #   （与训练时 delta 覆盖语义一致；v3.9 修复：旧版误用 sum 写入）
                a_step = torch.exp(log_a[..., 0])                       # (B,H)
                # kk (B,H,S,D) → kd (B,H,D)；s_kv (B,H,K,V)（FLA 布局）
                kd = kk.to(qq.dtype).squeeze(2)
                if getattr(self, 'kv_beta_tok', False):
                    bd = torch.sigmoid(torch.einsum('bhd,hd->bh', kd.float(),
                                                    self.kv_beta_w.float())
                                       + self.kv_beta_b.view(1, -1).float()).to(qq.dtype)
                else:
                    bd = torch.sigmoid(self.kv_beta_fla).view(1, -1).to(qq.dtype)  # (B,H)
                kd_w = kd                                                 # 写入键
                if self.kv_shift:
                    # v5.3DMK-decode: MEM 头的写入键 = 前一位置的键（状态携带；无携带时写自己的键，即序列首位置语义）
                    kp = (k_prev[0] if (k_prev is not None and k_prev[0] is not None)
                          else kd[:, :self.mem_heads])
                    kd_w = torch.cat([kp.to(kd.dtype), kd[:, self.mem_heads:]], dim=1)
                sv = torch.einsum('bhd,bhdv->bhv', kd_w, s_kv.to(qq.dtype))
                if self.state_split:
                    # v4.2: MEM 头组（0:2）在解码侧同样强制零衰减 + β=1（与训练一致）
                    mh = self.mem_heads
                    a_step = torch.cat([torch.ones_like(a_step[..., :mh]), a_step[..., mh:]], dim=-1)
                    bd = torch.cat([torch.ones_like(bd[..., :mh]), bd[..., mh:]], dim=-1)
                # 锚定 FLA 单 token 语义：S ← a·S + k⊗(β·v − β·a·(kS))（衰减在读出前应用）
                # v5.3V: v≠k 时 corr 用独立 value（v=k 退化为原对称写入）
                if self.kv_value_proj is not None:
                    vd = self.kv_value_proj(x).view(b, sx, self.heads, self.kv_dh) \
                        .float().squeeze(1)                            # (B,H,D)
                elif self.kv_v_dim is not None and self.kv_v_dim > self.kv_dh:
                    # v5.3V384: v = concat(k̂_256, v_extra_128)——承重墙半区 + 内容容量半区
                    vex_d = self.v_extra_proj(x).view(b, sx, self.heads,
                                                      self.kv_v_dim - self.kv_dh) \
                        .float().squeeze(1)                            # (B,H,Vext)
                    vd = torch.cat([kd, vex_d], dim=-1)                # (B,H,V)
                else:
                    vd = kd
                corr = vd - a_step.unsqueeze(-1) * sv                  # (B,H,D)
                s_new = a_step[..., None, None] * s_kv.to(qq.dtype) \
                    + (kd_w * bd.unsqueeze(-1)).unsqueeze(-1) * corr.unsqueeze(-2)  # (B,H,D,V)
                qq_r = qq.to(qq.dtype).squeeze(2)
                if self.kv_q_l2norm:
                    qq_r = qq_r / (qq_r.norm(dim=-1, keepdim=True) + 1e-6)
                if self.kv_shift:
                    # v5.3DMK-decode: MEM 头的查询 = 当前位置自己的键（与整段路径一致）
                    qq_r = torch.cat([kd[:, :self.mem_heads], qq_r[:, self.mem_heads:]], dim=1)
                    k_prev_new = (kd[:, :self.mem_heads].float(), k_prev_new[1])
                r = torch.einsum('bhd,bhdv->bhv', qq_r, s_new) \
                    * float(self.kv_dh) ** -0.5                         # 锚定 chunk_fwd_o scale
                if self.kv_v_dim is not None and self.kv_v_dim > self.kv_dh:
                    # v5.3V384: 值侧扩展读出压缩（V→d_head），替代 W_out_state（互斥）
                    r = torch.einsum('bhd,hde->bhe', r, self.W_v.to(r.dtype))
                if self.state_split and not self.pure_read:
                    # v4.2: aux 读出在 kv_dh 空间先做（W_out_state 压缩之前）；v5.3R0 切除见上
                    r_aux = torch.einsum('bhd,hde->bhe', r, self.o_read.to(r.dtype))
                    mix = torch.sigmoid(self.o_mix).view(1, -1, 1).to(r.dtype)
                    r = mix * r + (1 - mix) * r_aux
                if self.kv_ogate:
                    # v5.3OG: 解码侧 GDN 输出级（逐头 RMS + o_norm + sigmoid 门）
                    rms = r.float().pow(2).mean(dim=-1, keepdim=True).add_(1e-6).rsqrt()
                    r = r * rms.to(r.dtype) * self.o_norm_w.to(r.dtype).view(1, 1, -1)
                    r = r * torch.sigmoid(self.kv_g_proj(x).view(b, 1, self.heads,
                                          self.kv_dh)).to(r.dtype).squeeze(1)
                if self.kv_dh > self.d_head and self.kv_v_dim is None:
                    r = torch.einsum('bhd,hde->bhe', r, self.W_out_state.to(r.dtype))
                s_kv_new = s_new
                if self.dm_state:
                    # v5.3DM-decode: 侧记忆 O(1) 单步——锚定 FLA 语义（与主通道同约定）：
                    #   S ← a·S；corr = v − k·(a·S)；S ← a·S + (β·k)⊗corr；o = q·S·K^−0.5
                    #   输入按 prefill 同样口径取 bf16（q/k/v/β/g 均先舍入），递推本身 fp32。
                    d_k1 = self.dm_k(x).view(b, 1, self.dm_heads, self.dm_dim).to(torch.bfloat16)
                    d_k1 = (d_k1 / (d_k1.norm(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
                    d_q1 = None
                    if self.dm_shift:
                        # v5.3DSK-decode: 写入键 = 前一位置的键（状态携带；无携带时写自己的键），查询 = 当前位置自己的键
                        d_q1 = d_k1
                        d_k1 = (k_prev[1].to(d_q1.dtype).unsqueeze(1)
                                if (k_prev is not None and k_prev[1] is not None) else d_q1)
                        k_prev_new = (k_prev_new[0], d_q1[:, -1])
                    if d_q1 is None:
                        d_q1 = self.dm_q(x).view(b, 1, self.dm_heads, self.dm_dim).to(torch.bfloat16)
                    if self.dm_qnorm:
                        d_q1 = (d_q1 / (d_q1.norm(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
                    d_v1 = self.dm_v(x).view(b, 1, self.dm_heads, self.dm_dim).to(torch.bfloat16)
                    db1 = torch.sigmoid(self.dm_beta.view(1, 1, -1)
                                        + torch.einsum('bsd,hd->bsh', x.float(),
                                                       self.dm_beta_w.float())).to(torch.bfloat16)
                    kd = d_k1.float().squeeze(1)
                    qd = d_q1.float().squeeze(1)
                    vd = d_v1.float().squeeze(1)
                    bd = db1.float().squeeze(1)
                    if s_dm_prev is None:
                        S_dm = x.new_zeros(b, self.dm_heads, self.dm_dim, self.dm_dim,
                                           dtype=torch.float32)
                    else:
                        S_dm = s_dm_prev.to(torch.float32)
                    if self.dm_gate:
                        g1 = (-torch.exp(self.dm_A_log.float()).view(1, -1)
                              * torch.nn.functional.softplus(self.dm_a_proj(x).float()
                                                             + self.dm_dt_bias.float().view(1, -1)))
                        g1 = (g1.to(torch.bfloat16).float() * self.dm_gmask.view(1, -1)).squeeze(1)   # (B,H)
                        S_dm = S_dm * torch.exp(g1)[:, :, None, None]
                    sv = torch.einsum('bhkv,bhk->bhv', S_dm, kd)
                    S_dm = S_dm + (kd * bd[:, :, None]).unsqueeze(-1) * (vd - sv).unsqueeze(-2)
                    s_dm_new = S_dm
                    d_o1 = torch.einsum('bhkv,bhk->bhv', S_dm, qd) * float(self.dm_dim) ** -0.5
                    d_o1 = (d_o1.view(b, 1, self.dm_heads, self.dm_dim)
                            * self.dm_norm_g.to(d_o1.dtype).view(1, 1, 1, -1))
                    d_out_dec = self.dm_o(d_o1.reshape(b, 1, self.dm_heads * self.dm_dim))
                    d_out_dec = d_out_dec.view(b, 1, self.heads, self.d_head)
                    if self.dm_dynroute:
                        d_route = torch.sigmoid(self.dm_route.view(1, 1, -1, 1).float()
                                                + torch.einsum('bsd,hd->bsh', x.float(),
                                                               self.dm_route_w.float()).unsqueeze(-1)
                                                ).to(d_out_dec.dtype)
                    else:
                        d_route = torch.sigmoid(self.dm_route).view(1, 1, -1, 1).to(d_out_dec.dtype)
                    d_out_dec = d_out_dec * d_route
            elif s_kv is not None and sx == 1:
                # 增量单步（O(1) 解码，sum 写入）：S ← a·S + k̂⊗k̂；r = q·S
                a_step = torch.exp(log_a[..., 0])                       # (B,H)
                s_new = a_step[..., None, None] * s_kv \
                    + torch.einsum('bhd,bhv->bhdv',
                                   kk.to(qq.dtype).squeeze(2), kk.to(qq.dtype).squeeze(2))
                r = torch.einsum('bhd,bhdv->bhv', qq.to(qq.dtype).squeeze(2), s_new)
                s_kv_new = s_new
            elif self.kv_delta:
                r, s_kv_new = tops.kv_delta_scan_tbptt(qq, kk, cc_perm, log_a, s0=s_kv)
            elif getattr(tops, 'TRITON_OK', False):
                r, s_kv_new = tops.KvScanFn.apply(qq, kk, cc_perm, log_a, s_kv)
            else:
                r, s_kv_new = tops.kv_chunked_scan(qq, kk, cc_perm, log_a, chunk=128, s0=s_kv)
            if r is not None and r.dim() == 4:
                rp = r.permute(0, 3, 2, 1)                       # (B, kv_dh, S, H)
                if self.kv_dh < self.d_head:
                    rp = F.pad(rp, (0, 0, 0, 0, 0, self.d_head - self.kv_dh))
                out_l = out_l + self._kv_out(rp)
            elif r is not None:
                rp = r.permute(0, 2, 1)                          # (B, kv_dh, H)
                if self.kv_dh < self.d_head:
                    rp = F.pad(rp, (0, 0, 0, self.d_head - self.kv_dh))
                op_dec = rp.unsqueeze(2)
                if d_out_dec is not None:
                    op_dec = op_dec + d_out_dec.permute(0, 3, 1, 2).to(op_dec.dtype)
                out_l = out_l + self._kv_out_scaled(op_dec)

            if self.mem_extra:
                # v5.3M: 专用 MEM 永久组——c 流键（前三头）、g=0/β=1、专用 q_mem 查询。
                #   训练/首 token 走 chunk 调用；单步解码走手工 O(1) 更新（与标准通路同约定）。
                c_m = c.permute(0, 3, 2, 1).float()[..., :self.kv_dh]      # (B,H,S,kv_dh)
                k3 = c_m[:, :self.mem_heads].permute(0, 2, 1, 3).float()   # (B,S,3,kv_dh)
                k3 = k3 / (k3.norm(dim=-1, keepdim=True) + 1e-6)
                k3 = k3 * self.kv_beta.to(k3.dtype).view(1, 1, -1, 1)[:, :, :self.mem_heads]
                q3 = self.q_mem(x).view(b, s, self.mem_heads, self.kv_dh).float()
                if s == 1 and S_mem_prev is not None:
                    # 单步解码：S ← S + k̂⊗(k̂ − k̂·S)（a=1, β=1，k̂ 含标量 β 缩放），读出补 K^−0.5
                    kd = k3.squeeze(1)                                     # (B,3,kv_dh)
                    sm = S_mem_prev.to(kd.dtype)                           # (B,3,K,V)
                    sv = torch.einsum('bhd,bhdv->bhv', kd, sm)
                    corr = kd - sv
                    S_mem_new = sm + kd.unsqueeze(-1) * corr.unsqueeze(-2)
                    r3 = torch.einsum('bhd,bhdv->bhv', q3.squeeze(1), S_mem_new) \
                        * float(self.kv_dh) ** -0.5
                    o3 = r3.unsqueeze(1)                                   # (B,1,3,kv_dh)
                else:
                    g3 = x.new_zeros(b, s, self.mem_heads, dtype=k3.dtype)
                    b3 = torch.ones(b, s, self.mem_heads, device=x.device, dtype=k3.dtype)
                    o3, S_mem_new = chunk_gated_delta_rule(
                        q=q3, k=k3, v=k3, g=g3, beta=b3,
                        initial_state=S_mem_prev, output_final_state=True,
                        use_qk_l2norm_in_kernel=False)
                s_kv_new = (s_kv_new, S_mem_new)                 # 双组打包进同一状态槽
                o3g = self.o_gate_mem.to(o3.dtype).view(1, 1, self.mem_heads, self.kv_dh) * o3
                o3p = o3g.permute(0, 3, 1, 2)                    # (B,kv_dh,S,3)
                if self.kv_dh < self.d_head:
                    o3p = F.pad(o3p, (0, 0, 0, 0, 0, self.d_head - self.kv_dh))
                # 全 out-of-place 组合（in-place 切片对 autograd 版本计数有风险）
                head_new = out_l[:, :, :, :self.mem_heads] + o3p.to(out_l.dtype)
                out_l = torch.cat([head_new, out_l[:, :, :, self.mem_heads:]], dim=3)

        if self.est_head is not None:
            # v5.3DYE：EST 头的读出加进残差（est_W 零初始化：第 0 步恰好加 0）
            out_add, est_st = self._est(ids, c_tok, est_st)
        out = out_l.transpose(1, 2).contiguous().view(b, s, d)
        if self.est_head is not None:
            out = out + out_add.to(out.dtype)
        elif self.est_tagged is not None and est_hits is not None:
            out = out + self._est_tagged(est_hits).to(out.dtype)

        if self.kv_channel:
            kv_slot = (s_kv_new, s_dm_new) if self.dm_state else s_kv_new
            if self.kv_shift or self.dm_shift:
                # v5.3DSK/DMK-decode: 状态多带前一位置的键（MEM 头 / 侧记忆），供下一步解码或续块的首位置移位写入
                kv_slot = (s_kv_new, s_dm_new, k_prev_new) if self.dm_state else (s_kv_new, k_prev_new)
            if self.est_head is not None:
                kv_slot = kv_slot + (est_st,)                 # v5.3DYE：EST 的表状态随 kv 槽携带
            return out, (e[:, :, -1:], kv_slot)
        return out, e[:, :, -1:]

    def gen_model(self, a, b, c, d, e):

        combined = torch.cat([a, b, c, d, e], dim=-1)
        combined = self.head_linear(combined) * e
        term1 = a * b
        term2 = self.alpha1 * b + self.alpha2 * d
        term3 = a * (self.alpha3 * e + d)
        term4 = b * (c + e)
        return term1 + term2 + term3 + term4 + c * e + combined


class EmLinear(torch.nn.Module):
    """Weight generated live from the embedding bank: W = A @ em.weight[lo:hi].
    The em reference is held in a plain list (not a submodule) so parameters are
    not duplicated; gradients flow into the shared embedding."""

    def __init__(self, out_features, em, lo, hi, out_shape=None):
        super().__init__()
        R = out_shape[0] if out_shape else (hi - lo)
        self.A = torch.nn.Parameter(torch.randn(out_features, R) / R ** 0.5)
        self._em_ref = [em]
        self.lo, self.hi = lo, hi
        self.out_shape = out_shape

    def forward(self, x):
        w = self._em_ref[0].weight[self.lo:self.hi]
        if self.out_shape is not None:
            w = w.reshape(self.out_shape)
        return torch.nn.functional.linear(x, self.A @ w)


class EmFeedForward(torch.nn.Module):
    """Gated FFN with all three matrices generated from embedding-derived bases."""

    def __init__(self, hidden_size, ffn_hidden, em, act="silu"):
        super().__init__()
        R2 = hidden_size // 2
        self.ffn1 = EmLinear(ffn_hidden, em, 0, hidden_size)
        self.gate = EmLinear(ffn_hidden, em, 0, hidden_size)
        self.ffn2 = EmLinear(hidden_size, em, hidden_size,
                             hidden_size + R2 * ffn_hidden // hidden_size,
                             out_shape=(R2, ffn_hidden))
        self.act = {"relu": torch.nn.ReLU(), "silu": torch.nn.SiLU()}[act]

    def forward(self, x):
        x1 = self.ffn1(x)
        x2 = self.act(self.gate(x))
        return self.ffn2(x1 * x2)


class MoEFeedForward(torch.nn.Module):
    """Token-gated MoE-FFN: N gated-FFN experts, top-k routing (dense-compute,
    masked-accumulate formulation — correct, simple; token-sorted dispatch is a
    perf follow-up). Router zero-bias init -> near-uniform at start."""

    def __init__(self, hidden_size, act="silu", num_experts=4, topk=2, expert_hidden=None):
        super().__init__()
        eh = expert_hidden or hidden_size
        self.experts = torch.nn.ModuleList([FeedForward(hidden_size, act, ffn_hidden=eh) for _ in range(num_experts)])
        self.router = torch.nn.Linear(hidden_size, num_experts)
        self.topk = topk

    def forward(self, x):
        w = torch.softmax(self.router(x.float()), dim=-1)              # (B,S,N)
        topv, topi = w.topk(self.topk, dim=-1)
        topv = topv / (topv.sum(-1, keepdim=True) + 1e-9)
        if self.topk >= len(self.experts) and _FUSE3 and getattr(self, 'fast_all_selected', True):
            # （v5.6-TF5 里试过把下面这两遍「乘 + 加」融成一个 kernel：数值逐位相同，但同进程实测每步 +0.2 ms，没有收益，
            #   内核留在 fused_glue_ops.moe2_mix 作负结果存档，不接入模型。见 REPORT「第五批」。）
            # v5.6（2026-12-07，OPENASH_TRITON_FUSE3）：全部专家都被选中（topk ≥ 专家数；dmk 是 2 选 2）时的等价写法。
            #   此时每个 msk 恒为 1，乘以它是精确的恒等运算；省掉 msk 与 (x * msk)（每层前向 4 个、反向 8 个
            #   在整块隐藏态上的逐元素 kernel）。wt 的算法与通用路径逐字相同——注意 topv 是按大小排序的，
            #   必须用 topi 把它对回专家编号，不能直接取第 e 列（第一版就是这么写错的，哈希测试当场拦下）。
            #   前向逐位不变；梯度只差 fp32 末位（x 的四路梯度贡献的加法结合顺序变了，348 个张量里 2 个差 1e-10），
            #   所以放在 OPENASH_TRITON_FUSE3 后面，不与此前的配置混用（hash_fused_step.py 验证）。
            y = torch.zeros_like(x)
            for e, expert in enumerate(self.experts):
                wt = ((topi == e).to(x.dtype) * topv).sum(-1, keepdim=True)   # (B,S,1)
                y = y + wt * expert(x)
            return y
        y = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            msk = (topi == e).any(-1, keepdim=True).to(x.dtype)        # (B,S,1) selected tokens
            wt = (topi == e).to(x.dtype) * topv                        # (B,S,k) this expert's weight
            wt = wt.sum(-1, keepdim=True)                              # (B,S,1)
            y = y + wt * expert(x * msk) * msk
        return y


class FeedForward(torch.nn.Module):
    def __init__(self, hidden_size, act="relu", ffn_hidden=None):
        super(FeedForward, self).__init__()
        fh = ffn_hidden or hidden_size
        self.ffn1 = torch.nn.Linear(hidden_size, fh)
        self.ffn2 = torch.nn.Linear(fh, hidden_size)
        self.gate = torch.nn.Linear(hidden_size, fh)

        self.act = {"relu": torch.nn.ReLU(), "silu": torch.nn.SiLU()}[act]

    def forward(self, x):
        x1 = self.ffn1(x)
        if _use_fused(x) and isinstance(self.act, torch.nn.SiLU):   # v5.3-TF：silu(gate)*up 融成 1 个 kernel（bf16 下与参考实现逐位相同）
            xx = _fused.swiglu(self.gate(x), x1)
        else:
            xx = x1 * self.act(self.gate(x))
        return self.ffn2(xx)


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        if _use_fused(x):   # v5.3-TF：前向 1 个 kernel（参考实现 8 个），反向 1 个（autograd 约 12 个）
            return _fused.rms_norm(x, self.weight, self.eps)
        return self.weight * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)


class DecoderLayer(torch.nn.Module):
    def __init__(self, hidden_size, num_heads, voc_size, model_flag="train", use_fused=True,
                 state_rank=None, use_decay=True, pre_norm=False, ffn_act="relu",
                 decay_init=(0.001, 0.15), decay_v_std=0.0, kv_channel=False, kv_decay=0.98,
                 kv_norm_keys=False, kv_beta=False, kv_delta=False, kv_dim=None,
                 kv_backend='sum', kv_beta_init=0.0, short_conv=False, conv_kernel=4, kv_beta_tok=False,
                 em_ref=None, ffn_hidden=None, wkey_em=None, moe_ffn=False,
                 state_split=False, kv_out_gdn=False, mem_heads=2, gdn_core=False,
                 mem_force=False, asym_delta=False, mem_extra=False, kv_value_proj=False,
                 kv_q_l2norm=False, kv_decay_mod=False, moe_experts=4, pure_read=False,
                 kv_ogate=False, kv_v_dim=None, use_read=False, dm_state=False,
                 kv_decay_spread=False, kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999,
                 kv_gamma=False, kv_gamma_init=1.0, pos_mod=False, layer_idx=0, num_layers=1,
                 kv_decay_grad=False, dm_gate=False,
                 dm_dynroute=False, dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False, state_pos=False, pos_rows=384, pos_rank=64, lean=False, dm_dim=96, mem_identity_share=None, est_head=None, est_tagged=None):
        super(DecoderLayer, self).__init__()
        self.read = ReadChannel(hidden_size) if use_read else None
        self.self_attention_linear = MaxStateSuper(hidden_size, num_heads, voc_size, model_flag,
                                                   use_fused, state_rank, use_decay,
                                                   decay_init, decay_v_std,
                                                   kv_channel, kv_decay,
                                                   kv_norm_keys, kv_beta, kv_delta, kv_dim,
                                                   kv_backend, kv_beta_init, kv_beta_tok,
                                                   em_ref=em_ref, wkey_em=wkey_em,
                                                   state_split=state_split, kv_out_gdn=kv_out_gdn,
                                                   mem_heads=mem_heads, gdn_core=gdn_core,
                                                   mem_force=mem_force, asym_delta=asym_delta,
                                                   mem_extra=mem_extra,
                                                   kv_value_proj=kv_value_proj,
                                                   kv_q_l2norm=kv_q_l2norm,
                                                   kv_decay_mod=kv_decay_mod,
                                                   pure_read=pure_read,
                                                   kv_ogate=kv_ogate,
                                                   kv_v_dim=kv_v_dim,
                                                    dm_state=dm_state,
                                                    kv_decay_spread=kv_decay_spread,
                                                    kv_decay_spread_lo=kv_decay_spread_lo,
                                                    kv_decay_spread_hi=kv_decay_spread_hi,
                                                    kv_gamma=kv_gamma, kv_gamma_init=kv_gamma_init, pos_mod=pos_mod,
                                                    layer_idx=layer_idx,
                                                    num_layers=num_layers,
                                                    kv_decay_grad=kv_decay_grad,
                                                    dm_gate=dm_gate,
                                                    dm_dynroute=dm_dynroute,
                                                    dm_qnorm=dm_qnorm, dm_heads=dm_heads, dm_shift=dm_shift, kv_shift=kv_shift,
                                                    state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim,
                                                    mem_identity_share=mem_identity_share, est_head=est_head, est_tagged=est_tagged)
        if em_ref is not None:
            # v4.0: FFN 由 em 变换得到（fused CE/解码等其余路径不变）
            fh = ffn_hidden or hidden_size
            self.ffn = EmFeedForward(hidden_size, fh, em_ref, ffn_act)
        elif moe_ffn:
            self.ffn = MoEFeedForward(hidden_size, ffn_act, num_experts=moe_experts, topk=2,
                                      expert_hidden=(ffn_hidden or hidden_size) // 2)
        else:
            self.ffn = FeedForward(hidden_size, ffn_act)
        self.layer_norm = torch.nn.LayerNorm(hidden_size)
        self.pre_norm = pre_norm
        if pre_norm:
            self.norm1 = RMSNorm(hidden_size)
            self.norm2 = RMSNorm(hidden_size)

        # v3.7: depthwise causal short conv（GDN/DeltaNet/Mamba 标配）
        # 给线性注意力补上窗口内精确 n-gram 匹配能力
        self.short_conv = None
        if short_conv:
            self.short_conv = nn.Conv1d(hidden_size, hidden_size, conv_kernel,
                                        padding=conv_kernel - 1, groups=hidden_size,
                                        bias=False)
            nn.init.normal_(self.short_conv.weight, std=0.02)
            self.conv_gate = nn.Parameter(torch.zeros(hidden_size))  # per-ch gate

        self.alpha = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, x, ids, state=None, pos_offset=0, est_hits=None):
        ring_kv = None
        if isinstance(state, tuple):
            if len(state) == 5 and self.read is not None:
                ring_kv = (state[3], state[4])
                sub_state = state[:3]
            elif len(state) == 3:
                conv_buf = state[2]
                sub_state = (state[0], state[1])
            elif len(state) == 2:
                sub_state = state
        if self.pre_norm:
            xn = self.norm1(x)
            ring_kv = None
            if self.short_conv is not None:
                # v3.9: 因果 conv 增量解码支持——状态携带最近 k−1 个输入的滚动缓冲
                # （无缓冲的全序列路径不变；sx==1 时用缓冲重建左上下文）
                conv_buf = None
                sub_state = state
                if isinstance(state, tuple):
                    if len(state) == 5 and self.read is not None:
                        conv_buf, ring_kv = state[2], (state[3], state[4])
                        sub_state = (state[0], state[1])
                    elif len(state) == 3:
                        conv_buf = state[2]
                        sub_state = (state[0], state[1])
                xn_c = xn.transpose(1, 2)                          # (B, D, S)
                kc = self.short_conv.kernel_size[0]
                _cfused = False
                if conv_buf is not None and xn.shape[1] == 1:
                    cat = torch.cat([conv_buf, xn_c], dim=2)       # (B, D, buf+1)
                    # 最后一个输出位 = 真实 token 的因果卷积（tap 对齐：最新 token 用 w3）
                    xc = self.short_conv(cat)[:, :, cat.shape[2] - 1][:, :, None]
                    new_buf = cat[:, :, -(kc - 1):]
                elif (_FUSE5 and _FUSE5_CONV and _fused5.TRITON_OK and torch.is_autocast_enabled()
                      and xn.dtype == torch.float32 and xn.is_contiguous()):
                    # v5.6-TF5（OPENASH_TRITON_FUSE5）：短卷积块（卷积 + silu + 门 + 残差）融成一个前向 kernel + 两个反向 kernel
                    #   （fused_glue_ops.conv_block）。状态里的卷积缓冲照旧取自输入（与 eager 路径是同一批值），只是不再为它物化整块转置。
                    new_buf = xn_c[:, :, -(kc - 1):]
                    xn = _fused5.conv_block(xn, self.short_conv.weight, self.conv_gate)
                    _cfused = True
                else:
                    xc = self.short_conv(xn_c)[:, :, :xn.shape[1]]
                    new_buf = xn_c[:, :, -(kc - 1):]
                if not _cfused:
                    xn = xn + torch.nn.functional.silu(xc.transpose(1, 2)) * (1 + self.conv_gate)
            else:
                new_buf = None
                sub_state = state
                if isinstance(state, tuple) and len(state) == 5 and self.read is not None:
                    ring_kv = (state[3], state[4])
                    sub_state = (state[0], state[1])
            x1, sub_state = self.self_attention_linear(xn, ids, sub_state, pos_offset=pos_offset, est_hits=est_hits)
            if new_buf is not None:
                # 重打包：state = (e, S, conv_buf)（kv_channel）或 (e, conv_buf)
                if isinstance(sub_state, tuple) and len(sub_state) == 2:
                    sub_state = (sub_state[0], sub_state[1], new_buf)
                else:
                    sub_state = (state, None, new_buf)
            x = x + self.ffn(self.norm2(x1))
            if self.read is not None:
                x, ring_kv = self.read(x, ring_kv)
                state = (*sub_state, ring_kv[0], ring_kv[1])
            else:
                state = sub_state
        else:
            x1, state = self.self_attention_linear(x, ids, state, pos_offset=pos_offset, est_hits=est_hits)
            x = self.layer_norm(self.alpha * self.ffn(x1) + (1 - self.alpha) * x)
        return x, state


class FusedCrossEntropy(torch.autograd.Function):
    """线性层 + CrossEntropy 融合：不物化 [N, V] logits（B=8,S=512,V=23004 fp32 约 377MB，
    反向链路上还有同量级的 softmax 中间量）。

    前向分块计算 logits → logsumexp + 目标 logit；反向重算 logits 分块，
    手工推导梯度：gx = (softmax - onehot) @ W，gW = (softmax - onehot)^T @ x。
    GEMM FLOPs 与普通路径相同，仅反向多一次 logits 重算，换来 O(chunk·V) 的峰值显存。
    """

    @staticmethod
    def forward(ctx, x, weight, targets, chunk_size):
        N = x.shape[0]
        lse = torch.empty(N, dtype=torch.float32, device=x.device)
        loss = x.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            # v5.6（2026-12-07）：autocast 下逐块转换权重时，`weight.t()` 每块都是新的视图、缓存命中不了，
            #   一块一次 (768×23004) 的 bf16 拷贝。这里在循环外只转一次：舍入结果与逐块转换相同，前向逐位不变。
            if torch.is_autocast_enabled():
                wb = weight.to(torch.get_autocast_dtype('cuda'))
                xb = x.to(torch.get_autocast_dtype('cuda'))
            else:
                wb, xb = weight, x
            # v5.6-TF4a：逐行 kernel 直接读 bf16 的 logits，省掉整块的 fp32 拷贝；v5.6-TF4b：把前向算出的这块 logits 留给反向，省掉反向的重算
            #   （只在训练里留：评测的前向不需要，不多占显存）。
            _t4a = (_TRITON_FUSE4 and _TRITON_FUSE2 and _fused2.TRITON_OK
                    and xb.dtype == torch.bfloat16 and wb.dtype == torch.bfloat16)
            _t4b = _t4a and _CE_BF16_BWD and _CE_BF16_GEMM and any(ctx.needs_input_grad)   # 这里在 no_grad 块内，不能用 is_grad_enabled() 判断
            keep = torch.empty((N, weight.shape[0]), dtype=xb.dtype, device=x.device) if _t4b else None
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                if _t4b:
                    logits = keep[s:e]
                    torch.mm(xb[s:e], wb.t(), out=logits)
                elif _t4a:
                    logits = xb[s:e] @ wb.t()
                else:
                    logits = (xb[s:e] @ wb.t()).float()
                if _TRITON_FUSE2 and _fused2.TRITON_OK:      # v5.6-TF2：logsumexp + 目标 logit 融成一个逐行 kernel
                    l_, t_ = _fused2.lse_gather(logits, targets[s:e])
                else:
                    l_ = torch.logsumexp(logits, dim=-1)
                    t_ = logits.gather(1, targets[s:e, None]).squeeze(1).float()
                lse[s:e] = l_
                loss = loss + (l_ - t_).sum()
        ctx.save_for_backward(x, weight, targets, keep if keep is not None else lse)
        ctx.chunk_size = chunk_size
        return loss / N

    @staticmethod
    def backward(ctx, g):
        x, weight, targets, lse = ctx.saved_tensors
        # v5.6-TF4b：第四个保存的张量是前向留下的 bf16 logits（二维）；否则是旧路径里的 lse（一维，反向里本就不用的占位）
        keep = lse if (lse is not None and lse.dim() == 2) else None
        N, d = x.shape
        scale = float(g) / N   # forward 返回 mean，这里补 1/N
        if _CE_BF16_BWD:
            # v5.3-CEB（2026-12-05）：块放大到 _CE_BWD_CHUNK；logits 的重算不变。默认关闭。
            #   矩阵乘的类型：这里按 x 的类型做（dmk 的 x 是 fp32 残差流，所以三个矩阵乘是 fp32 kernel）；
            #   OPENASH_CE_BF16_GEMM=1（v5.5-CG）时才是 bf16 —— 与前向里 autocast 下的 logits 矩阵乘同一精度。
            #   权重梯度按块顺序原地累加（16:30 修改：此前把各块都留着、最后一次性求和，要多占约 1.7 GB 显存，
            #   学习率探测里桌面程序显存占用一高就撞过一次显存不足；原地累加的耗时相同，峰值回到默认路径的水平）。
            gd = torch.bfloat16 if _CE_BF16_GEMM else x.dtype
            wb = weight.to(gd)
            gx = torch.empty_like(x)
            gW = None
            for s in range(0, N, _CE_BWD_CHUNK):
                e = min(s + _CE_BWD_CHUNK, N)
                xc = x[s:e].to(gd)
                if keep is not None:                      # v5.6-TF4b：直接用前向留下的 bf16 logits
                    logits = keep[s:e]
                else:
                    logits = (xc @ wb.t()).float()
                if _TRITON_FUSE2 and _fused2.TRITON_OK:      # v5.6-TF2：softmax − onehot + 舍入融成一个逐行 kernel
                    pb = _fused2.softmax_minus_onehot(logits, targets[s:e], gd)
                else:
                    p = torch.softmax(logits, dim=-1)
                    p.scatter_add_(1, targets[s:e, None], p.new_full((e - s, 1), -1.0))   # p - onehot(target)
                    pb = p.to(gd)
                gx[s:e] = (pb @ wb) * scale
                part = (pb.t() @ xc).float()
                if gW is None:
                    gW = part                      # 第一块直接接管（新张量）
                else:
                    gW += part                     # 之后各块按固定顺序原地累加，不多开大张量
            if gW is None:
                gW = weight.new_zeros(weight.shape, dtype=torch.float32)
            gW *= scale
            return gx, gW.to(weight.dtype), None, None
        chunk = ctx.chunk_size
        wf = weight.float()
        gx = torch.empty_like(x)
        gW = torch.zeros(weight.shape[0], d, dtype=torch.float32, device=x.device)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            logits = (x[s:e] @ weight.t()).float()
            p = torch.softmax(logits, dim=-1)
            neg_one = p.new_full((e - s, 1), -1.0)
            p.scatter_add_(1, targets[s:e, None], neg_one)   # p - onehot(target)
            gx[s:e] = ((p @ wf) * scale).to(x.dtype)
            gW += (p.t() @ x[s:e].float()) * scale
        return gx, gW.to(weight.dtype), None, None


class OpenASH_V3(torch.nn.Module):
    def __init__(self, voc_size, hidden_size, num_heads, num_layers, max_seq_len=8192, model_flag="train",
                 use_fused=True, state_rank=64, ce_chunk=256, use_decay=True,
                 pre_norm=False, ffn_act="relu", decay_init=(0.001, 0.15), decay_v_std=0.0,
                 kv_channel=False, kv_decay=0.98, kv_norm_keys=False, kv_beta=False, kv_delta=False,
                 kv_dim=None, kv_backend='sum', kv_beta_init=0.0, short_conv=False, kv_beta_tok=False,
                 em_weights=False, ffn_hidden=None, id_weight=False, wkey_rank=64, tied_head=False,
                 moe_ffn=False, state_split=False, kv_out_gdn=False, no_pos=False, mem_heads=2,
                 gdn_core=False, mem_force=False, asym_delta=False, mem_extra=False,
                 kv_value_proj=False, kv_q_l2norm=False, kv_decay_mod=False, moe_experts=4,
                 em_factor_r=None, pure_read=False, kv_ogate=False, kv_v_dim=None, use_read=False,
                 dm_state=False, kv_decay_spread=False, kv_decay_spread_lo=0.90,
                 kv_decay_spread_hi=0.999, kv_gamma=False,
                 kv_gamma_init=1.0, pos_mod=False, kv_decay_grad=False,
                 dm_gate=False, dm_dynroute=False, dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False, state_pos=False, pos_rows=384, pos_rank=64, lean=False, dm_dim=96, mem_identity_share=None, est_head=None, est_tagged=None, est_ptr=None):
        super(OpenASH_V3, self).__init__()
        self.max_seq_len = max_seq_len
        self.ce_chunk = ce_chunk
        # v5.6（2026-12-07）：OPENASH_CE_FWD_CHUNK=N 时前向按 N 个 token 分块。只在 OPENASH_CE_BF16_BWD=1 时生效
        #   （那条路径的反向分块由 OPENASH_CE_BWD_CHUNK 决定，与本值无关；默认路径的反向沿用前向的块，不能动）。
        #   块越大，逐块的算子越少（每块约 10 个）；前向 loss 的累加顺序随之改变（fp32 求和的结合顺序），
        #   所以默认不设 = 既有数值逐位不变。
        if _CE_BF16_BWD:
            _fc = int(os.environ.get('OPENASH_CE_FWD_CHUNK', '0') or 0)
            if _fc > 0:
                self.ce_chunk = _fc

        if em_factor_r:
            # v5.3EF: em 因子化 E(voc,R)@P(R,dim)——等规模资金来源（R=192 省 ~13.1M）
            self.em = FactorizedEmbedding(voc_size, em_factor_r, hidden_size)
        else:
            self.em = torch.nn.Embedding(voc_size, hidden_size, padding_idx=0)
        # v4.1: token-id 查表权重调制通路（state_em 模式；共享一张表服务所有层）
        self.wkey_em = nn.Embedding(voc_size, wkey_rank) if id_weight else None
        nn.init.normal_(self.wkey_em.weight, mean=0.0, std=0.02) if self.wkey_em is not None else None

        # v4.0: em 作为权重库——每层大权重 = A @ em 切片（与输入嵌入共享梯度），LM 头与 em 绑定
        em_ref = self.em if em_weights else None

        # v3: 可学习位置编码（GPT-2 风格），补上 v1/v2 完全缺失的位置信息
        # v5.3DMP：状态位置码本开启时不再构造输入端的位置嵌入（位置由各层的状态位置码本给出，no_pos 必须为 True）
        assert not (state_pos and not no_pos), 'v5.3DMP: state_pos requires no_pos=True (the input-level pos_em is replaced)'
        if state_pos:
            self.pos_em = None
        else:
            self.pos_em = torch.nn.Embedding(max_seq_len, hidden_size)
            nn.init.normal_(self.pos_em.weight, mean=0.0, std=0.02)

        self.decoder_layers = torch.nn.ModuleList(
            [DecoderLayer(hidden_size, num_heads, voc_size, model_flag, use_fused, state_rank, use_decay,
                          pre_norm, ffn_act, decay_init, decay_v_std, kv_channel, kv_decay,
                          kv_norm_keys, kv_beta, kv_delta, kv_dim, kv_backend, kv_beta_init,
                          short_conv, kv_beta_tok=kv_beta_tok,
                          em_ref=em_ref, ffn_hidden=ffn_hidden, wkey_em=self.wkey_em,
                          moe_ffn=moe_ffn, state_split=state_split, mem_heads=mem_heads,
                          kv_out_gdn=kv_out_gdn,
                          gdn_core=gdn_core, mem_force=mem_force, asym_delta=asym_delta,
                          mem_extra=mem_extra, kv_value_proj=kv_value_proj,
                          kv_q_l2norm=kv_q_l2norm, kv_decay_mod=kv_decay_mod,
                          moe_experts=moe_experts, pure_read=pure_read,
                          kv_ogate=kv_ogate, kv_v_dim=kv_v_dim, use_read=use_read,
                          dm_state=dm_state, kv_decay_spread=kv_decay_spread,
                          kv_decay_spread_lo=kv_decay_spread_lo,
                          kv_decay_spread_hi=kv_decay_spread_hi,
                          kv_gamma=kv_gamma,
                          kv_gamma_init=kv_gamma_init,
                          pos_mod=pos_mod,
                          layer_idx=i, num_layers=num_layers,
                          kv_decay_grad=kv_decay_grad,
                          dm_gate=dm_gate,
                          dm_dynroute=dm_dynroute,
                          dm_qnorm=dm_qnorm, dm_heads=dm_heads, dm_shift=dm_shift, kv_shift=kv_shift,
                          state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim,
                          mem_identity_share=mem_identity_share, est_head=est_head, est_tagged=est_tagged)
             for i in range(num_layers)])
        self.est_tagged = est_tagged
        self.final_norm = RMSNorm(hidden_size) if pre_norm else None
        self.em_weights_tied = em_weights
        self.tied_head = tied_head
        self.no_pos = no_pos
        if em_weights:
            self.head_score = None
            self._head_weight = self.em.weight
        elif tied_head:
            self.head_score = None
            self._head_weight = self.em.weight
            self.logit_scale = nn.Parameter(torch.tensor(float(hidden_size) ** -0.5))
            self.logit_scale = nn.Parameter(torch.tensor(float(hidden_size) ** -0.5))
        else:
            self.head_score = nn.Linear(hidden_size, voc_size, bias=False)
        # v5.3DYE3（2026-12-13）：输出端上下文与连击门控直通词表指针（EST-PTR，复用 baseline_gdn_mem.ESTPtrHead）。
        #   放在构造末尾，确保此前所有参数在同种子下与 v53dy 逐位相同；fc2 零初始化 → 第 0 步与 dy 逐位相同。
        self.est_ptr = None
        if est_ptr is not None:
            assert est_head is None and est_tagged is None, 'v5.3DYE3: cannot combine est_ptr with est_head / est_tagged'
            from baseline_gdn_mem import ESTPtrHead
            with torch.random.fork_rng():                            # 不消耗外层 RNG，保证此前及后续 m.em 初始化与 v53dy 逐位相同
                torch.manual_seed(2024)
                self.est_ptr = ESTPtrHead(hidden_size=hidden_size, est_slots=int(est_ptr), gate_hidden=32)

    def _hidden(self, x, state=None, pos_offset=0):
        """前向到最后一层隐藏态（不含 LM head）。"""
        b, s = x.shape
        ids = x  # 保留原始 token id，供各层 state_em 查表

        pos = torch.arange(pos_offset, pos_offset + s, device=x.device).clamp(max=self.max_seq_len - 1)
        x = self.em(x) + (0.0 if self.no_pos else self.pos_em(pos))

        est_hits, est_sts_new = None, None
        if self.est_tagged is not None:
            import est_table as _est
            A_, ngrams_ = self.est_tagged
            prev_ests = state[-1] if (state is not None and len(state) == len(self.decoder_layers) + 1) else [None] * len(ngrams_)
            need_st = (not self.training) or (state is not None)
            est_hits, est_sts_new = [], []
            for ng, est_s in zip(ngrams_, prev_ests):
                h_, pid_, st_ = _est.slot_lookup_tagged(ids, est_s, A_, ngram=ng, need_state=need_st)
                est_hits.append((h_, pid_))
                est_sts_new.append(st_)
        if state is None:
            state = [None] * len(self.decoder_layers)
        else:
            state = list(state[:len(self.decoder_layers)])
        for i, decoder_layer in enumerate(self.decoder_layers):
            if est_hits is not None:
                x1, state[i] = decoder_layer(x, ids, state[i], pos_offset=pos_offset, est_hits=est_hits)
            else:
                x1, state[i] = decoder_layer(x, ids, state[i], pos_offset=pos_offset)
            x = x1 + x
        if self.est_tagged is not None:
            state.append(est_sts_new)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x, state

    def forward(self, x, state=None, pos_offset=0):
        ids = x
        ptr_st = state[-1] if (self.est_ptr is not None and state is not None and len(state) == len(self.decoder_layers) + 1) else None
        h, state = self._hidden(ids, state, pos_offset)
        logits = (h @ self._head_weight.t() * self.logit_scale) if (self.em_weights_tied or self.tied_head) else self.head_score(h)
        if self.est_ptr is not None and not getattr(self, 'ptr_off', False):
            logits, ptr_st_new = self.est_ptr(h, logits, ids, ptr_state=ptr_st, need_state=True)
            state.append(ptr_st_new)
        elif self.est_ptr is not None:
            state.append(ptr_st)
        return logits, state

    def forward_loss(self, ids, targets, state=None, pos_offset=0, fused_ce=True):
        """训练用：hidden → fused CE，跳过 [N, V] logits 物化。targets 为下一 token id。"""
        x, state = self._hidden(ids, state, pos_offset)
        w = self._head_weight if (self.em_weights_tied or self.tied_head) else self.head_score.weight
        logit_scale = self.logit_scale if (self.em_weights_tied or self.tied_head) else 1.0
        if self.est_ptr is not None:
            from fla.modules.fused_cross_entropy import FusedCrossEntropyLoss
            logits = (x @ w.t() * logit_scale) if (self.em_weights_tied or self.tied_head) else self.head_score(x)
            if not getattr(self, 'ptr_off', False):
                logits = self.est_ptr(x, logits, ids)
            loss = FusedCrossEntropyLoss(inplace_backward=True, reduction='mean')(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            return loss, state
        if fused_ce:
            loss = FusedCrossEntropy.apply(x.reshape(-1, x.shape[-1]) * logit_scale, w,
                                           targets.reshape(-1), self.ce_chunk)
        else:
            logits = x @ w.t() * logit_scale
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))
        return loss, state


if __name__ == '__main__':

    # 定义超参数
    voc_size = 12506
    num_layers = 8
    hidden_size = 2 ** 6 * num_layers
    num_heads = num_layers
    max_seq_len = 1024
    learning_rate = 0.001
    batch_size = 32
    num_epochs = 1000

    # 初始化模型
    model = OpenASH_V3(voc_size=voc_size, hidden_size=hidden_size, num_heads=num_heads,
                       num_layers=num_layers, max_seq_len=max_seq_len)
    params = 0
    for i in model.parameters():
        if i.shape != torch.Size([]):
            params += i.numel()
    print(params)
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=3)  # 忽略填充标记的损失计算
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 训练循环
    start_time = time.time()
    for epoch in range(num_epochs):
        data = torch.randint(low=0, high=voc_size, size=(batch_size, 50))  # 输入序列长度为50
        input_tensor = data[:, :-1]
        target_tensor = data[:, 1:]

        # 前向传播
        output, _ = model(input_tensor)

        # 将输出reshape以适应 CrossEntropyLoss 的输入要求
        output = output.reshape(-1, voc_size)
        target_tensor = target_tensor.reshape(-1)

        # 计算损失
        loss = criterion(output, target_tensor)
        optimizer.zero_grad()  # 清除梯度

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}--')

    print("Training complete.{}".format(time.time() - start_time))
