"""统一 A/B 训练入口：同 seed / 同数据顺序 / 同预算（2500 步 × bs32 × L384）。

用法: python train_ab.py --arch v32 --out ab_v32
arch: v30 (pure cummax) | v31 (v3.1 decay) | v32 (v3.2 decay+现代化) | tf (Transformer 基线)
"""
import argparse
import json
import math
import os
import time

import torch

from open_ash_v3 import OpenASH_V3
from baseline_tf import TransformerLM

DEV = 'cuda'
DATA = r'F:\OpenASH2605\minimind_data\pretrain_cached_30000_384.pt'
VOC, HID, HEADS, LAYERS = 23004, 768, 8, 12


def build(arch):
    if arch == 'gdnm':
        # GM-1（2026-12-08）：官方 FLA GDN 的主干 + OpenASH 的 MEM 头旁路（baseline_gdn_mem.py），等规模 106,014,268（GDN 的 99.7%）。
        #   动机与设计见 REPORT「📐 预注册：GM-1」。
        import baseline_gdn_mem
        return baseline_gdn_mem.FlaMemWrapper(baseline_gdn_mem.build_gdn_mem())
    if arch == 'gdnm2':
        # GM-2（2026-12-09）：与 gdnm 只差一处——MEM 读出按 OpenASH 的 _kv_out 口径归一化后再进残差（106,014,748，GDN 的 99.7%）。
        #   见 REPORT「📐 预注册：GM-2」。
        import baseline_gdn_mem
        return baseline_gdn_mem.FlaMemWrapper(baseline_gdn_mem.build_gdn_mem(read_norm=True))
    if arch == 'gdnm3':
        # GM-3（2026-12-09，用户裁定重开）：与 gdnm2 只差一处——MEM 键里身份段（码本）与学习扩展段各自归一化后按 sqrt(占比)
        #   拼接，身份段恰占一半能量（gm2 训练结束时只有 0.4%–0.7%，键几乎完全是对隐藏态的投影）。参数与 gdnm2 相同。
        import baseline_gdn_mem
        return baseline_gdn_mem.FlaMemWrapper(baseline_gdn_mem.build_gdn_mem(read_norm=True, identity_share=0.5))
    if arch == 'gdnm4':
        # GM-4（2026-12-1x）：与 gdnm3 只差一处——MEM 键里身份段的能量占比从 0.5 改成 0.35。参数与 gdnm3 相同。
        import baseline_gdn_mem
        return baseline_gdn_mem.FlaMemWrapper(baseline_gdn_mem.build_gdn_mem(read_norm=True, identity_share=0.35))
    if arch == 'gdnm5':
        # GM-5（2026-12-12）：官方 FLA GDN 主干 + 带精确标签校验的双头 EST（2-gram + 3-gram，各 16384 槽位；无线性 MEM 旁路）。
        #   动机：dye2 在 dy 上以 +0.935 碾压 GDN 召回，机制读数显示双头 EST 取代了线性 MEM 头；去掉吃 7.9M 参数与 +22 ms 的线性 MEM，
        #   保留 GDN 约 95% 的 FFN，只用 ~1.1M 参数 + 384 KB 状态，冲击「LM 持平 GDN + 召回大幅领先 GDN」。
        import baseline_gdn_mem
        return baseline_gdn_mem.FlaMemWrapper(baseline_gdn_mem.build_gdn_est())
    if arch == 'gdnm6':
        # GM-6（2026-12-13）：纯官方 FLA GDN 主干 + 输出端上下文与连击门控的直通词表指针（EST-PTR，2g+3g，各 16384 槽位，状态 384 KB）。
        #   动机：GM-5 机制读数显示「语义词嵌入 → 96 维瓶颈 → 残差流 → lm_head」串扰严重，同表只提取到 +0.713（dye2 为 +1.306）；
        #   跳过 96 维瓶颈直接对命中的 token id 加门控 logit 偏置，仅 24,898 参数，保留 GDN 98.4% FFN，无层内开销。
        import baseline_gdn_mem
        return baseline_gdn_mem.FlaMemWrapper(baseline_gdn_mem.build_gdn_ptr())
    if arch in ('m2', 'gdn', 'dn'):
        import baseline_fla
        return baseline_fla.FlaLMWrapper(baseline_fla.BUILDERS[arch]())
    if arch == 'v36b1':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla', kv_beta_init=4.0)
    if arch == 'v43':
        # 历史对齐注：scale_v43_15k checkpoint 无 kv_out_gate（训练时该机制未生效/未创建），
        # kv_out_gdn 必须为 False——否则探针会走上训练从未见过的 RMS+门路径（loader DRIFT 已证）
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, kv_beta_tok=True, no_pos=True)
    if arch == 'v42':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True)
    if arch == 'v46':
        # v4.6: GDN 核心——键宽突破 c 流上限（96+32=128）、MEM 组永久化、per-token β、RMS 直连
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, gdn_core=True, k_extra=16)
    if arch == 'v51':
        # v5.1: 公平规模裁决版——v50 架构 + tied head + 专家减半（98.7M ≤ GDN 106M）
        return OpenASH_V3(23004, 1024, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=128, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=1024, tied_head=True)
    if arch == 'v50':
        # v5.0: 架构重构追 GDN——hidden 1024 / d_head 128（GDN 同构）/ kv128 / MEM 3/8 / 6 层肥层
        return OpenASH_V3(23004, 1024, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=128, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048)
    if arch == 'v53l':
        # v5.3L: v53 冠军通路（恒开门 kv_out_gdn + per-token β）回灌 v50 容量骨架
        #       （hidden 1024 / d_head 128 / kv128 / 6 层肥层 FFN2048 / MEM 3/8）——容量与通路合体验证
        return OpenASH_V3(23004, 1024, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=128, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True)
    if arch == 'v52':
        # v5.2: 恒开门单变量——KV 输出 RMS+per-channel 门（去除 kv_gate=0 阻断）
        #       （v49 冠军基座 6L×FFN2048 + 唯一变量 kv_out_gdn）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True)
    if arch == 'v53':
        # v5.3: per-token β 直连单变量（sigmoid(w·k̂+b)，恒开下不被阻断）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True)
    if arch == 'v53m':
        # v5.3M: v53 冠军配方 + 专用 MEM 永久组增量隔离——c 流键 g=0/β=1、专用 q_mem、
        #        ones-init 门进 MEM 头槽位；标准通路不动（参数 ~118.7M，+1.3M 如实披露）。
        #        动机：v54 在 gap=128 召回 +0.93（家族最佳）但整体负——隔离长距收益不带 WRITE 宽键
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          mem_extra=True)
    if arch == 'v53q':
        # v5.3Q: 检索 query L2 归一化（GDN 的 use_qk_l2norm_in_kernel=True 语义隔离）——
        #        我们归一化 k 但从不归一化 q；|q|=1 钉死检索锐度（配对召回差距嫌疑之二）。
        #        其余 = v53 冠军配方逐位不动（参数同 v53 117.4M，零新增）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          kv_q_l2norm=True)
    if arch == 'v53w':
        # v5.3W: 状态容量解封——kv_dim 96→192（每层 delta 状态 74K→295K，4×；GDN 内窥
        #        实测其状态 786K/层 = 10.7× 我们——配对召回/利用差距的头号嫌疑是容量而非校准）。
        #        o 经逐头 W_out_state 压回 d_head；~123M（+5.7M 如实披露）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=192, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True)
    if arch == 'v53gw':
        # v5.3GW: KV 读出幅值旋钮 γ_kv——DMDA-2x 伪影信号的受控检验。逐层可学习标量
        #        （init 1.0 恒等启动，+1 参数/层），其余 = v53w 逐位不动；对照 w@15k 12.65
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=192, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          kv_gamma=True)
    if arch == 'v53gw2':
        # v5.3GW2: γ_kv init 2.0 可学习——双应用（DMDA-2x）在 w 架构上的精确等价重演。
        #        隔离实验：w 单独受 2× KV 支路梯度能否复现 dm-2x 的 12.08？
        #        复现→优化路径效应为真配方轴；不复现→dm 交互特有，全线闭合
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=192, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          kv_gamma=True, kv_gamma_init=2.0)
    if arch == 'v53e2':
        # v5.3E2: 等规模状态比例重分配——kv256 状态全额保留，FFN 专家 4→2，
        #         104.8M 严格低于 GDN 106.3M（用户命题：只调状态比例、同规模达 GDN 水平）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2048, kv_out_gdn=True,
                          kv_beta_tok=True)
    if arch == 'v53d7':
        # v5.3D7: 等规模最后一杠杆——深度轴。em 因子化 R=192（省 13.1M ≈ 一层）兑换第 7 层
        #         （kv256 状态 7×295K = 3.67M 总量，深度 7 vs GDN 5 层深度优势）；
        #         ~104.4M ≈ GDN 106.3M 的 98.2%（等规模约束内）
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2048, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192)
    if arch == 'v53og':
        # v5.3OG: GDN 输出级复刻（读侧嫌疑 #2，最后一项）——逐头 RMS over kv_dh + o_norm
        #        权重 + sigmoid 输入门（g_proj），替代跨头轴 RMS + 静态门；其余 = v53w 逐位不动
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=192, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_ogate=True, kv_beta_tok=True)
    if arch == 'v53r0':
        # v5.3R0: aux 读出切除（pure_read）——诊断显示模型长训练中主动调低 aux 权重
        #        （o_mix 0.95→0.88），假设 aux 混合稀释读出精度（利用曲线 0.24 差距的读侧嫌疑）。
        #        零参数变化，纯功能消融；其余 = v53w 逐位不动
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=192, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          pure_read=True)
    if arch == 'v53f1':
        # v5.3F1: 三兄弟架构融合（用户命题）——kr 宽状态(kv256)+6层 × e2↔kr 专家中位(3)
        #         × d7 em 因子化(R=192，中性已证) ≈ 105.9M = GDN 99.6%（严格等规模）。
        #         从零重训（非蒸馏），等规模验证融合架构能否超越三兄弟单模（kr 9.58 / e2 9.98）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=3, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2048, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192)
    if arch == 'v53f1':
        # v5.3F1: 三兄弟架构融合（用户命题）——kr 宽状态(kv256)+6层 × e2↔kr 专家中位(3)
        #         × d7 em 因子化(R=192，中性已证) ≈ 105.9M = GDN 99.6%（严格等规模）。
        #         从零重训（非蒸馏），等规模验证融合架构能否超越三兄弟单模（kr 9.58 / e2 9.98）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=3, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2048, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192)
    if arch == 'v53v384':
        # v5.3V384: 值侧扩展再战 kv384——K 顶 kernel 帽(256)，V 扩到 384（FLA 无 V 帽，
        #          GDN 自身即 K256/V512）；v = concat(k̂_256, v_extra_128) 保承重墙；
        #        状态 8×256×384 = 786K/层 = GDN 逐层持平、总量 1.2×；~139.6M（+31.4% 如实披露）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_v_dim=384, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          pure_read=True)
    if arch == 'v53dme':
        # v5.3DME: 等规模 DMDA——dm_v2（111.2M）裁剪至 ≤GDN 106.3M：FFN 2048→1792（−12.5%）
        #         + kv256→240（−6.25%，饱和律 ≥192 召回安全）；侧记忆 4×96/衰减分化/对称写入
        #         全部不动（承重墙+制胜机制）；105.18M = GDN 98.9%，比 f1（105.8M）还小。
        #         目标：f1 9.85 的等规模纪录正面挑战（预注册已成文）
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True, kv_decay_spread=True,
                          kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999)
    if arch == 'v53dmep':
        # v5.3DMEP: dme + 位置条件化递推调制——E1 动态权重的 e_t 轴移植：β/衰减逐位置
        #         查表偏移（零初始化恒等启动，+32K 参数/层，零 FLOPs）；等规模内 105.41M
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True, kv_decay_spread=True,
                          kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999,
                          pos_mod=True)
    if arch == 'v53dmg':
        # v5.3DMG: dme + 深度分级衰减先验——GDN 40k 实测配方移植（L0 1.4tok→深层 16tok
        #         的深度梯度；我方全层平坦 3.7tok）。零参数零 FLOPs，纯初始化；105.18M 等规模
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True, kv_decay_spread=True,
                          kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999,
                          kv_decay_grad=True)
    if arch == 'v53dms':
        # [2026-11-28 勘误] 本变体的全部 run 在 kv_loga 初始化 bug（2026-11-22 引入）之后训练：逐头衰减散布未生效（统一初值 γ=0.98）。此处显式不传 kv_decay_spread，与实际训练配方一致。
        # v5.3DMS: dme + 侧记忆门控 delta（GDN 式输入调制衰减）——长程外推失败的架构正解：
        #        侧记忆本就是 GDN 几何却无衰减；给它 GDN 的外推机制。头间半衰期散布
        #        69/231/1386/13863 tok，a_proj 零初始化（起点=静态衰减）；+21.6K 参数等规模内
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True)
    if arch == 'v53dms8':
        # v5.3DMS8：侧记忆做大——召回假说：侧记忆（GDN 几何，4头×96）的容量是召回的瓶颈。
        #        v53dms 的配方原样，侧记忆 4头×96 → 8头×96（状态容量翻倍，门控衰减初值表按 4 头模式循环两遍）；
        #        多出的约 8.26M 参数用 FFN 抵（隐层 1792 → 1280），总参数 ≤ GDN 106.3M（等规模货币 = FFN）。
        #        单旋钮对照 v53dms@160k（LM 代价）与 GDN@320k（召回）；其余（统一初值、门控、3 MEM 头、anchor）逐项相同。
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1280, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True, dm_heads=8,
                          dm_gate=True)
    if arch == 'v53dsk':
        # v5.3DSK: 侧记忆移位写入——召回假说：把侧记忆从"同位置自联想"改成显式的"上下文 → 下一 token"转移记忆。
        #        侧记忆用前一位置的键写当前 token 的值（k_{t-1} → v_t）；查询与键同源于一个上下文，匹配精确。
        #        dms 的配方原样，零新增参数（105,197,148）；对照 dms@80k / dms@160k。
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True, dm_shift=True)
    if arch == 'v53dmk':
        # v5.3DMK: 主记忆 MEM 永久头移位写入——永久头存"上下文 → 下一 token"的转移表（永不遗忘），
        #        其余 5 个学习衰减头保持对称写入（身份自命中不变）。dms 的配方原样，零新增参数。
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True, kv_shift=True)
    if arch == 'v53dmn':
        # v5.3DMN（NOPE-1，2026-12-07）：dmk 去掉输入端的位置嵌入——no_pos=True，并把这张表从模块里摘掉
        #   （少 1,572,864 参数：103,624,284）。构造时仍照常初始化 pos_em 再摘除，所以其余参数的初值与 dmk 逐位相同
        #   （配对从同一起点出发）。动机：位置嵌入只在 0–383 行上训练过，训练长度之外是净负担（dmk@160k 在推理时把位置
        #   钳到 383，@2048 整体 −0.65%、远端 −0.85%）；训练长度以内去掉它的在役代价是推理时 +1.44%（diag_pos_384），
        #   重新训练能不能补回来只能实测。对照 dmk@80k（同数值路径同批）。预注册见 REPORT「NOPE-1」。
        m = OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True,
                       pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                       kv_beta_tok=True, em_factor_r=192, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True)
        m.pos_em = None
        return m
    if arch == 'v53dx':
        # v5.3DX（LEAN-1，2026-12-08）：精简版——dmn 去掉 ① 衰减最大值通道与 aux 读出，主干换成 GDN 的形状，省下的参数全部给 FFN。
        #   lean=True：不建 combined / decay_v / decay_b / head_linear / alpha1–3 / o_read / o_mix（默认关闭的构造开关，其余变体逐位不变）；
        #   7 层 → 5 层（与 GDN 相同），键宽 240 → 256；MEM 头 × 3（移位写入）+ WRITE 头 × 5、侧记忆 4 头 × 96、身份码本、v = k̂ 全部不变；
        #   MoE 专家隐层 896 → 2432。105,673,949 参数 = GDN 的 99.4%（FFN 28.9M → 56.1M）；每步约 158 ms（dmn 212，GDN 130）。
        #   对照 dmn@80k（同配方同数据同种子）。预注册见 REPORT「LEAN-1」。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=4864, kv_out_gdn=True,
                       kv_beta_tok=True, em_factor_r=192, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        m.pos_em = None
        return m
    if arch == 'v53dy':
        # v5.3DY（LEAN-2，2026-12-08）：dx + 满秩词嵌入——把 OpenASH 全部变体共用的秩 192 因子化嵌入（4.5M，v5.3EF 用它换了一层）
        #   换回 768 维的 nn.Embedding（17.7M，与 GDN 相同），FFN 专家隐层 2432 → 1856 腾出参数，保持等规模。
        #   动机：LEAN-1 里 dx 的训练 loss 一致更低而验证 ppl 略高——FFN 参数在这份语料上的边际价值低于注意力侧；
        #   满秩嵌入不耗时，且是与 GDN 比较时共有的混杂因素。其余与 dx 逐项相同（lean=True、5 层、键宽 256、无位置嵌入）。
        #   初始化取 N(0, 1/√3)：与因子化嵌入的输出标准差相同（E ~ N(0,1)，P 的默认均匀初始化方差 1/576，192 × 1/576 = 1/3），
        #   所以两条 run 的输入尺度一致，只差秩。对照 dmn@80k 与 dx@80k。预注册见 REPORT「LEAN-2」。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
    if arch == 'v53dyi':
        # v5.3DYI（2026-12-11）：dy + MEM 键里身份段占一半能量——GM-3 的发现搬进 dm 系（dy 里这个占比自然只有 2%–10%）。
        #   与 dy 只差一个构造开关 mem_identity_share=0.5：MEM 头（3 个永久头）的键由「96 维身份 + 160 维学习扩展联合归一化」
        #   改成两段各自归一化后按 sqrt(0.5) 拼接；WRITE 头、侧记忆、其余全部不变。零新增参数（105,494,237）；
        #   同种子下初始权重与 v53dy 逐位相同（构造开关不消耗随机数）。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True, mem_identity_share=0.5)
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
    if arch == 'v53dy4':
        # v5.3DY4（2026-12-1x）：dy + MEM 头数 3 → 4（WRITE 头 5 → 4）。与 v53dy 逐项相同，只把 mem_heads 从 3 改成 4：主记忆 8 个头里
        #   前 4 个是永久头（零衰减、β = 1、移位写入 + 查询绑定），其余 4 个是学习衰减的 WRITE 头。零新增参数（所有形状只由 heads = 8 决定）。
        #   其余全部变体的构造逐位不变。预注册见 REPORT_v35.md。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=4, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
    if arch == 'v53dye':
        # v5.3DYE（2026-12-12）：dy + EST 头（精确槽位转移表，est_table.py）。与 v53dy 逐项相同，只多一个构造开关 est_head=4096：
        #   每层多一张 4096 槽位的表，地址 = 以 t−1 结尾的 token 二元组的哈希，值 = token t 的 96 维身份码；位置 t 用「以当前 token 结尾的
        #   二元组」去查，读出经零初始化的 est_W（96 → 768）加进残差——第 0 步与 v53dy 逐位相同。多 5 × 96 × 768 = 368,640 个参数
        #   （105,862,877 = GDN 的 99.6%）。动机与设计见 REPORT「设计草案：EST」。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True, est_head=4096)
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
    if arch == 'v53dye2':
        # v5.3DYE2（2026-12-12）：dy + 带精确标签校验的双头 EST（2-gram + 3-gram，各 16384 槽位，全模型共享表只存 tag+token_id，状态约 0.38 MB）。
        #   动机：dye 机制读数显示 2-gram A=4096 在非重复片段上误报率 12%–18%（碰撞 + 常见二元组歧义），限制了模型对 EST 的信任；
        #   带标签直接映射表消除碰撞误报，3-gram 把非重复误报率压低 10× 到 1.8%（gap 384 命中精确率 91.8%）。
        #   每层多两个零初始化的 est_Ws（2 × 96 × 768），总多 737,280 参数（106,231,517 = GDN 的 99.94%），第 0 步与 dy 逐位相同。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True,
                       est_tagged=(16384, (2, 3)))
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
    if arch == 'v53dye3':
        # v5.3DYE3（2026-12-13）：dy + 输出端上下文与连击门控直通词表指针（EST-PTR，2g+3g 各 16384 槽位，状态 384 KB）。
        #   把 GM-6 获胜的 EST-PTR 搬回 OpenASH 线，替换 dye2 的逐层 96 维残差投影：仅多 24,898 参数（105,519,135 = GDN 99.27%），
        #   零层内开销，保留 dy 原有 3 个永久 MEM 头 + 5 个 WRITE 头 + 侧记忆，检验能否在召回上再破 dye2 / GM-6 并同步改善 dy 的 LM。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True,
                       est_ptr=16384)
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
    if arch == 'v53dz':
        # v5.6-SM（SM-1，2026-12-09）：dy + 侧记忆升级——4 头 × 96 → 6 头 × 256（每层状态 36.9K → 393K，是 GDN 的一半），
        #   MoE 专家隐层 1856 → 1088 腾参数，等规模 105,495,067（GDN 的 99.2%）。dy 的其余配置逐项不变（lean、5 层、键宽 256、
        #   MEM 3 + WRITE 5、v = k̂、MEM 头移位、满秩词嵌入、无位置嵌入）。动机：FAIR-1 之后「视差距决定侧记忆升级」——
        #   三通道里真正的内容寻址记忆只有侧记忆。对照臂 v53zc（只缩 FFN）把 FFN 的代价分离出来。见 REPORT「SM-1」。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2176, kv_out_gdn=True,
                          kv_beta_tok=True, use_read=False,
                          dm_state=True, dm_heads=6, dm_dim=256,
                          dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        m.pos_em = None
        return m
    if arch == 'v53zc':
        # v5.6-SM 对照臂：dy 只把 MoE 专家隐层缩到 1088（侧记忆不动），87,784,157（GDN 的 82.6%）。
        #   与 v53dz 的差 = 侧记忆升级本身的效应；与 dy 的差 = FFN 缩小的代价。不计入等规模榜。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2176, kv_out_gdn=True,
                          kv_beta_tok=True, use_read=False,
                          dm_state=True,
                          dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        m.pos_em = None
        return m
    if arch == 'v53dw':
        # v5.6-SM2（SM-2，2026-12-09）：更小的侧记忆升级——dy + 侧记忆 4 头 × 256（状态 36.9K → 262K / 层，参数 +9.8M），
        #   MoE 专家隐层 1856 → 1408 腾参数（FFN 42.8M → 32.4M），104,994,557（GDN 的 98.8%）。dy 的其余配置逐项不变
        #   （lean、5 层、键宽 256、MEM 3 + WRITE 5、v = k̂、MEM 头移位、满秩词嵌入、无位置嵌入）。
        #   SM-1 结局映射里「下一步试更小的升级」那一场：6 × 256 时内存效应 −3.56%、FFN 代价 +10.19%；按两个斜率外推，
        #   这一档约为 +5% 的代价对 −2.5% 的收益（净亏）。用户 2026-12-09 裁定实测。对照臂 v53zd（只缩 FFN）。见 REPORT「SM-2」。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=2816, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True, dm_heads=4, dm_dim=256,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        m.pos_em = None
        return m
    if arch == 'v53zd':
        # v5.6-SM2 对照臂：dy 只把 MoE 专家隐层缩到 1408（侧记忆不动），95,163,357（GDN 的 89.5%）。
        #   与 v53dw 的差 = 侧记忆升级本身的效应；与 dy 的差 = FFN 缩小的代价。不计入等规模榜。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=2816, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        m.pos_em = None
        return m
    if arch == 'v53dsb':
        # v5.3DSB: 合并移位写入——侧记忆（dsk）与主记忆 MEM 永久头（dmk）同时移位，两处都存"上下文 → 下一 token"的转移。
        #        RECALL-2 筛选里两处单独生效（dmk 在 5/5 gap 领先 GDN@160k，dsk 3/5），改的是不同部件；本变体测二者是否叠加。
        #        dms 的配方原样，零新增参数（105,197,148）；对照 dmk@80k / dms@80k / GDN@160k。
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True, dm_shift=True, kv_shift=True)
    if arch == 'v53dmp':
        # v5.3DMP: 状态位置码本——位置像 token 身份一样进入状态通道（用户 2026-12-05 的方向："把 pos_em 变成类似 state_em 的 state pos em"）。
        #        每层自己的低秩码本（位置→64→768），索引钳到训练长度 0–383（没有未训练的行），加到 c 上参与衰减最大值扫描与
        #        gen_model 的内容项；记忆的键只用 token 身份（键里混入绝对位置会让换位重复的段落对不上转移表）。
        #        输入端的全局 pos_em 不再使用。dmk 的配方原样；净减 1,056,761 参数（104,140,387）。
        #        对照 dmk@80k / dms@80k / GDN@160k。
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True, kv_shift=True,
                          no_pos=True, state_pos=True, pos_rows=384, pos_rank=64)
    if arch == 'v53dml':
        # [2026-11-28 勘误] 本变体的全部 run 在 kv_loga 初始化 bug（2026-11-22 引入）之后训练：逐头衰减散布未生效（统一初值 γ=0.98）。此处显式不传 kv_decay_spread，与实际训练配方一致。
        # v5.3DML: dms + Loom 读端口移植——侧记忆→主头的读端口由静态逐头标量改为逐 token 门控
        #        route = σ(dm_route_h + x·w_h)，w 零初始化（起点 = dms 逐位等价）；+43K 参数
        #        依据：LoomFormer 消融中"读端口动态化"是最重要因素（去掉后只保留 75.4%）
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True, dm_dynroute=True)
    if arch == 'v53dmq':
        # [2026-11-28 勘误] 本变体的全部 run 在 kv_loga 初始化 bug（2026-11-22 引入）之后训练：逐头衰减散布未生效（统一初值 γ=0.98）。此处显式不传 kv_decay_spread，与实际训练配方一致。
        # v5.3DMQ: dms + 侧记忆 query L2 归一化（与 k 同口径；GDN 的 l2norm 语义）——单旋钮对照 dms@40k
        #        侧记忆本就是 GDN 几何却无衰减；给它 GDN 的外推机制。头间半衰期散布
        #        69/231/1386/13863 tok，a_proj 零初始化（起点=静态衰减）；+21.6K 参数等规模内
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True, dm_qnorm=True)
    if arch == 'v53dmh':
        # [2026-11-28 勘误] 本变体的全部 run 在 kv_loga 初始化 bug（2026-11-22 引入）之后训练：逐头衰减散布未生效（统一初值 γ=0.98）。此处显式不传 kv_decay_spread，与实际训练配方一致。
        # v5.3DMH: 混合侧记忆——前 2 头门控（GDN 式输入调制衰减，管外推）+ 后 2 头永久纯 delta
        #         （管召回）。dme（全永久）召回胜 GDN @128-384、dms（全门控）LM 胜——两头兼保的设计
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=2)
    if arch == 'v53dn':
        # v5.3DN：MEM 永久头消融——dms 的真实配方（统一初值）+ mem_heads=0：
        #        前 3 个头不再强制零衰减/β=1，8 个头全部学习衰减（单旋钮，对照 dms@80k）。
        #        state_split 保留（aux 读出 o_read/o_mix 不变）。参数量与 dms 相同。
        # [2026-11-28 勘误] 本变体的全部 run 在 kv_loga 初始化 bug（2026-11-22 引入）之后训练：逐头衰减散布未生效（统一初值 γ=0.98）。此处显式不传 kv_decay_spread，与实际训练配方一致。
        # v5.3DMS: dme + 侧记忆门控 delta（GDN 式输入调制衰减）——长程外推失败的架构正解：
        #        侧记忆本就是 GDN 几何却无衰减；给它 GDN 的外推机制。头间半衰期散布
        #        69/231/1386/13863 tok，a_proj 零初始化（起点=静态衰减）；+21.6K 参数等规模内
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=0, mem_force=False, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True,
                          dm_gate=True)
    if arch == 'v53dme_ns':
        # v5.3DME_NS：v53dme 的统一初值版（散布未生效时的实际配方）——复现 dme@80k / dme_t1024 的训练；
        #        dme@40k 本身在 bug 之前训练（带散布），仍由 v53dme 复现
        # v5.3DME: 等规模 DMDA——dm_v2（111.2M）裁剪至 ≤GDN 106.3M：FFN 2048→1792（−12.5%）
        #         + kv256→240（−6.25%，饱和律 ≥192 召回安全）；侧记忆 4×96/衰减分化/对称写入
        #         全部不动（承重墙+制胜机制）；105.18M = GDN 98.9%，比 f1（105.8M）还小。
        #         目标：f1 9.85 的等规模纪录正面挑战（预注册已成文）
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=240, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=1792, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True)
    if arch == 'v53rf1':
        # v5.3RF1: ASH-F1 + 回看通道（ReadChannel，O(1) 逐字回访窗 512 + 2头×64 读注意力
        #         + 零初始化门）——人类式"有限工作记忆 + 返回去看"机制；数学 CoT 试金石。
        #        参数 ≈ ASH-F1 + 2.75M（读通道 7 层）；推理状态 +3.7MB（固定）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=3, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2048, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=True)
    if arch == 'v53dm':
        # v5.3DM: 双记忆 Delta 架构（DMDA）——d7 底座（7层 kv256 2专家 em因子化）+ 逐头
        #        多尺度衰减分化（γ 0.90~0.999 对数散布）+ DMDA 侧记忆（4头×96 纯学习
        #        k/q/v GDN 几何迷你复刻，内容寻址第二记忆，逐头路由门）；多步 CoT 课程主战场。
        #        ~108.6M（GDN 102%，近等规模）；侧记忆暂只接 prefill/评测路径（解码态线程后补）
        return OpenASH_V3(VOC, HID, 8, 7, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2048, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192, use_read=False,
                          dm_state=True, kv_decay_spread=True,
                          kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999)
    if arch == 'v53ef':
        # v5.3EF: 等规模资金来源实验——em 因子化 R=192（省 13.1M）兑换 kv256 状态
        #        （8×384×384×6 = 7.08M 元素 = GDN 3.93M 的 1.8×）；104.5M ≈ GDN 106.3M 的 98.3%。
        #        命题：同规模、只调状态比例（FFN 与 em 份额 → 状态份额）逼近 GDN LM
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                          mem_heads=3, mem_force=True, ffn_hidden=2048, kv_out_gdn=True,
                          kv_beta_tok=True, em_factor_r=192)
    if arch == 'v53k':
        # v5.3K: kv_dim 256（每层状态 8×256×256 = 524K = GDN 786K 的 67%）——容量阶梯第三级
        #        （96→192 已证 LM −2.7%；256 为 kernel 极限探测位）；~131M 如实披露
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True)
    if arch == 'v53g':
        # v5.3G: 输入调制衰减（GDN 三件套最后一件的语义隔离）——g_t = -exp(A_log)·
        #        softplus(a_proj(x_t)+dt_bias)，静态逐头衰减 → 逐 token 调制；起点等价静态。
        #        叠加在 v53w 状态解封之上（累积配方）；~124M（+3.1K/层 如实披露）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=192, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          kv_decay_mod=True)
    if arch == 'v53v':
        # v5.3V: 独立 value 投影（非对称写入）隔离实验——kv_delta 时代 v=k̂ 对称外积只能存
        #        token 身份 payload；GDN/DeltaNet 的 v 为独立学习投影。配对召回差距（rep 2.84
        #        vs 2.27 @gap=32）的头号嫌疑。其余 = v53 冠军配方逐位不动（~120.9M，+3.5M 如实披露）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, kv_beta_tok=True,
                          kv_value_proj=True)
    if arch == 'v54':
        # v5.4: 非对称双组 kv192——MEM 3×96 永久组 + WRITE 5×128 学习键组（两调用）
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048, kv_out_gdn=True, asym_delta=True)
    if arch == 'v49':
        # v4.9: 肥层集中实验——6 层 × 专家 1024（总参数与 v44 持平），对标 GDN 5 层肥层集中
        return OpenASH_V3(VOC, HID, 8, 6, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, ffn_hidden=2048)
    if arch == 'v48':
        # v4.8: MEM 头组（0:3）永久存储强制——g=0 + β=1 零衰减全覆盖（头组分化核心验证）
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True)
    if arch == 'v48b':
        # 归档复刻说明：scale_v53onv48_15k 的真实配置——v48 基座 + per-token β
        # （原 v53 计划为 v49 基座+恒开门+β，但当时 kv_out_gdn 穿透缺失且基座为 12L，见 REPORT §14）
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True, kv_beta_tok=True)
    if arch == 'v47':
        # v4.7: 键宽隔离实验——v44 冠军配方 + 128 维键（96 c 流 + 32 学习扩展）
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          gdn_core=True)
    if arch == 'v45':
        # v4.5: 容量档第二级（MEM 4 头 = 半数头永久记忆；kv_dh 受 c 流宽度约束 ≤96）
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=4)
    if arch == 'v44':
        # v4.4: delta 容量扩充（kv_dh 48→96）+ MEM 组扩容（2→3 头），对标 GDN 纯 delta 容量
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=96, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, moe_ffn=True, state_split=True, mem_heads=3,
                          mem_force=True)
    if arch == 'v41':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, id_weight=True)
    if arch == 'v40':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, em_weights=True, ffn_hidden=2048)
    if arch == 'v39':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_chunk', kv_beta_init=4.0,
                          short_conv=True)
    if arch == 'v38':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True, kv_beta_tok=True)
    if arch == 'v37':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla', kv_beta_init=4.0,
                          short_conv=True)
    if arch == 'v36':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04,
                          kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                          kv_dim=48, kv_backend='delta_fla')
    if arch == 'v30':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=512, model_flag='train',
                          use_fused=True, use_decay=False)
    if arch == 'v31':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=512, model_flag='train',
                          use_fused=True, use_decay=True)
    if arch == 'v32':
        return OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                          use_fused=True, use_decay=True,
                          pre_norm=True, ffn_act='silu',
                          decay_init=(0.0001, 0.35), decay_v_std=0.04)
    if arch == 'v33':
        m = OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True,
                       pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04)
        # 分层多尺度：顶层 6 层改为慢通道（γ ∈ [0.995, 0.9995]，半衰期 138~1386 tok）
        # —— 保留 v3.2 的快通道学习，同时给远程逐字记忆专用的状态载体
        with torch.no_grad():
            for layer in m.decoder_layers[6:]:
                s = torch.linspace(0.0005, 0.005, HID)
                layer.self_attention_linear.decay_b.copy_(torch.log(torch.expm1(s)))
        return m
    if arch == 'v34':
        m = OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True,
                       pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98)
        # 分层多尺度（同 v33）：顶层 6 层慢通道
        with torch.no_grad():
            for layer in m.decoder_layers[6:]:
                s = torch.linspace(0.0005, 0.005, HID)
                layer.self_attention_linear.decay_b.copy_(torch.log(torch.expm1(s)))
        return m
    if arch == 'v35':
        m = OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True,
                       pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True)
        with torch.no_grad():
            for layer in m.decoder_layers[6:]:
                s = torch.linspace(0.0005, 0.005, HID)
                layer.self_attention_linear.decay_b.copy_(torch.log(torch.expm1(s)))
        return m
    if arch == 'v35s':
        m = OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True,
                       pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=48)
        with torch.no_grad():
            for layer in m.decoder_layers[6:]:
                s = torch.linspace(0.0005, 0.005, HID)
                layer.self_attention_linear.decay_b.copy_(torch.log(torch.expm1(s)))
        return m
    if arch == 'v35d':
        m = OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True,
                       pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True,
                       kv_beta=False, kv_delta=True)
        with torch.no_grad():
            for layer in m.decoder_layers[6:]:
                s = torch.linspace(0.0005, 0.005, HID)
                layer.self_attention_linear.decay_b.copy_(torch.log(torch.expm1(s)))
        return m
    if arch == 'tf':
        return TransformerLM(VOC, HID, HEADS, 11, max_seq_len=2048)
    raise ValueError(arch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=150)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default=r'F:\OpenASH2605\minimind_data\pretrain_cached_30000_384.pt')
    ap.add_argument('--eval_every', type=int, default=2000)
    ap.add_argument('--anchor_lambda', type=float, default=0.0,
                    help='召回锚定：kv_beta_w/o_mix 向初值的相对 L2 惩罚系数（0=关闭）')
    ap.add_argument('--seq_len', type=int, default=384,
                    help='训练窗长（v5.3 长窗协议：384→1024，同 token 预算下 bs 等比缩减）')
    # v5.6-ML（2026-12-08）：多长度周期验证——NOPE-1 之后定下的口径「判读以多个检查点、多个长度的均值为准」。
    #   每次验证在训练窗长之外再评几个长度（逗号分隔；每个长度 256 个验证窗，批大小按 32×384 个 token 等比缩放），
    #   写进日志的 val_loss_L<长度> 字段。默认空 = 只评训练窗长，与此前全部 run 的行为逐位一致（验证在 no_grad 下进行，
    #   不改变训练数值，也不消耗采样器与 RNG）。
    ap.add_argument('--eval_lengths', type=str, default='',
                    help='周期验证时额外评估的窗长，逗号分隔（如 1024,2048）；默认空 = 只评训练窗长')
    ap.add_argument('--accum', type=int, default=1,
                    help='梯度累积微批数（等效 batch = batch_size × accum；优化步数/调度/Token 量不变）')
    ap.add_argument('--save_every', type=int, default=0,
                    help='中途 checkpoint：每隔多少步另存 model_step{N}.pt（0=关闭；终点仍存 model.pt）')
    ap.add_argument('--resume_every', type=int, default=0,
                    help='续训存档：每隔多少步把完整训练状态（模型/优化器/步数/采样器/RNG/日志）原子写入 resume_latest.pt（0=关闭）')
    ap.add_argument('--resume_from', type=str, default='',
                    help='从指定的 resume_latest.pt 续训（须与原 run 的 --steps 等参数一致）')
    ap.add_argument('--stop_after', type=int, default=0,
                    help='测试专用：到这一步（存完续训状态后）直接退出，不写终点产物，用来模拟"存档后崩溃"')
    # v5.3-DMuon（2026-12-05，用户指定）：--optim dmuon 时矩阵参数走 Muon（DMuon 的 Newton–Schulz kernel 与更新规则，
    #   见 dmuon_single.py），其余参数保持本脚本原有的 AdamW 设置（--lr / betas 0.9,0.95 / wd 0.01）不变；
    #   两组学习率按同一条调度曲线（线性预热 + 余弦到 10%）分别缩放。默认 adamw：与此前全部 run 逐位一致。
    ap.add_argument('--optim', choices=['adamw', 'dmuon'], default='adamw')
    # v5.6-FA（2026-12-07）：AdamW 用 torch 的融合内核（fused=True：矩估计与更新在同一个 kernel 里、按同一个公式计算，
    #   只是浮点舍入顺序不同；每步少十来个 foreach kernel，约省 8 ms）。默认关闭 = 与此前全部 run 逐位一致。
    ap.add_argument('--fused_adam', action='store_true', help='AdamW 走融合内核（数值只差舍入顺序；默认关闭）')
    ap.add_argument('--muon_lr', type=float, default=0.02, help='Muon 组峰值学习率（--optim dmuon）')
    ap.add_argument('--muon_momentum', type=float, default=0.95)
    ap.add_argument('--muon_wd', type=float, default=0.0)
    ap.add_argument('--ns_backend', choices=['gram', 'direct'], default='gram')
    # v5.4-LC（2026-12-06）：长序列续训
    ap.add_argument('--init_from', type=str, default='',
                    help='从一份现成的 model.pt 出发开始一段新的训练：只加载权重，优化器 / 步数 / 采样器都从头开始。'
                         '与 --resume_from 同时给出时以续训存档为准（那才是同一段训练的接续）。默认空 = 与此前全部 run 逐位一致')
    ap.add_argument('--span_seed', type=int, default=23,
                    help='数据采样器（窗口起点）的随机种子。默认 23 = 此前全部 run；要和另一个模型采到同一批窗口时设同一个值')
    ap.add_argument('--init_seed', type=int, default=2024,
                    help='模型初始化的随机种子（build 之前的 torch.manual_seed）。默认 2024 = 此前全部 run，默认路径逐位不变；'
                         '换一个值得到一条独立的 run：初始化不同，数据顺序（--span_seed）不变。GM-3 的复现种子用（2026-12-10）')
    args = ap.parse_args()
    arch = args.arch
    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    L = args.seq_len
    eval_lengths = [int(x) for x in args.eval_lengths.split(',') if x.strip()]      # v5.6-ML：多长度周期验证（默认空）

    torch.manual_seed(2024)
    # 完整性门 + 快速加载（v5.3 启动优化，2026-11-29）：实际被加载的文件每次启动做整文件 SHA-256
    #   （缓存损坏时自动隔离并从源重建，不依赖 mtime）；原路径 = 逐成员 CRC 约 4 分钟 + 逐成员读取约 10 分钟。
    from fastdata import load_stream
    from ckpt_guard import assert_zip_integrity
    stream = load_stream(args.data).cuda()
    n_val = 200_000
    val_stream = stream[-n_val:]
    train_stream = stream[:-n_val]
    val_win = val_stream.unfold(0, L + 1, 1)
    train_win = train_stream.unfold(0, L + 1, 1)
    gen = torch.Generator(device='cpu').manual_seed(args.span_seed)

    def crop(bs):
        while True:
            i = torch.randint(0, train_win.shape[0], (bs,), generator=gen)
            yield train_win[i].cuda()

    torch.manual_seed(args.init_seed)                 # 默认 2024 = 此前全部 run；全局随机数在 build 之后没有别的用处（采样器用自己的生成器）
    model = build(arch).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[{args.arch}] params: {n_params:,}')

    n_win_eval = 256
    @torch.no_grad()
    def evaluate(bs=None, length=None):
        # v5.3 长窗协议修复：评估批必须随窗长等比缩放（原硬编码 bs=32 在 T=1024 时是训练批的
        #   2.7 倍，每次评估把显存顶到天花板 → 分配器碎片化重试风暴，436ms→6129ms/step 渐进崩溃）
        l_ = length or L                     # v5.6-ML：length=None 时就是训练窗长，走原来的路径
        vw = val_win if l_ == L else val_stream.unfold(0, l_ + 1, 1)
        if bs is None:
            bs = max(2, (32 * 384) // l_)
        model.eval()
        n_win = min(256, vw.shape[0])
        stride = max(1, vw.shape[0] // n_win)
        starts = (torch.arange(0, n_win, device=DEV) * stride)
        tot, cnt = 0.0, 0
        for s in range(0, n_win, bs):
            idx = starts[s:s + bs]
            win = vw[idx]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = model.forward_loss(win[:, :-1], win[:, 1:], fused_ce=True)
            tot += loss.item() * win[:, :-1].numel()
            cnt += win[:, :-1].numel()
        model.train()
        torch.cuda.empty_cache()
        return tot / cnt

    if args.optim == 'dmuon':
        from dmuon_single import DMuonSingle, default_muon_predicate
        opt = DMuonSingle(list(model.named_parameters()), use_muon=default_muon_predicate, lr=args.muon_lr,
                          momentum=args.muon_momentum, weight_decay=args.muon_wd, ns_backend=args.ns_backend,
                          adamw_lr=args.lr, adamw_betas=(0.9, 0.95), adamw_weight_decay=0.01)
        print(f'[dmuon] Muon params {len(opt.param_groups[0]["params"])} '
              f'({sum(p.numel() for p in opt.param_groups[0]["params"]):,} elements) | '
              f'AdamW params {len(opt.param_groups[1]["params"])} | muon_lr {args.muon_lr} adamw_lr {args.lr} '
              f'| momentum {args.muon_momentum} wd {args.muon_wd} | ns {args.ns_backend}')
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01,
                                fused=args.fused_adam)

    # v5.3R: 召回锚定——向初始值锚定的绝对 L2 惩罚（仅 kv_beta_w + o_mix）。
    #   依据：移植实验证明 15k→40k 的召回侵蚀由 β 锐化（kv_beta_w 范数翻倍，LM 代价仅 +0.03）
    #   与 o_mix 漂移（MEM 头读出下降，单因子恢复 +0.39）因果驱动；全局 WD 方向对 o_mix 错误
    #   （拉向 0 而非 init 4.0），故用 toward-init 锚定。注意：kv_beta_w 为零初始化，
    #   禁用相对 L2（分母→0 会硬锁死 β），必须用绝对 L2；λ=4e-4 对应无约束漂移总量
    #   （β_w ~6 + o_mix ~120 的 ‖Δ‖² 合计）时惩罚 ≈ 0.05 loss。λ=0 关闭（默认）。
    anchored = []
    if args.anchor_lambda > 0:
        for n_, p_ in model.named_parameters():
            if n_.endswith('kv_beta_w') or n_.endswith('o_mix'):
                anchored.append((n_, p_, p_.detach().clone()))
        print(f'[anchor] recall anchor on {len(anchored)} tensors, lambda={args.anchor_lambda}')

    def anchor_loss():
        if not anchored:
            return torch.zeros((), device=DEV)
        s = torch.zeros((), device=DEV)
        for _, p_, p0 in anchored:
            s = s + (p_.float() - p0.float()).pow(2).sum()
        return args.anchor_lambda * s

    def lr_at(step):
        if step < args.warmup:
            return args.lr * step / args.warmup
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * p)) * 0.9 + args.lr * 0.1

    # v5.4-LC（2026-12-06）：长序列续训的起点——只加载权重，优化器 / 步数 / 采样器都从头开始；先在当前窗长上
    #   量一次验证损失作为起点记录（不消耗采样器与 RNG，不影响后续训练数值）。默认不开 = 与此前全部 run 逐位一致。
    val_at_init = None
    if args.init_from and not args.resume_from:
        assert_zip_integrity(args.init_from, 'init weights')
        model.load_state_dict(torch.load(args.init_from, map_location='cpu', weights_only=True))
        print(f'[{args.arch}] initialized from {args.init_from} (weights only: fresh optimizer, step counter from 1)')
        val_at_init = evaluate()
        print(f'[{args.arch}]   val before the first step (seq_len {L}): {val_at_init:.4f} | ppl {math.exp(min(val_at_init, 20)):.2f}')

    it = crop(args.batch_size)
    log, t0, t_off, start_step = [], time.time(), 0.0, 1
    if args.resume_from:
        # 续训（2026-11-29）：恢复模型/优化器/数据采样器/RNG 状态与日志，从存档的下一步接着跑。
        #   与不中断的运行数值等价：数据顺序由 gen 的状态决定，LR 调度只依赖 step，模型无其他随机性；
        #   等价性由 test_resume.sh 实测（不中断 300 步 对 150 步 + 续训 150 步，逐位比对）。
        assert_zip_integrity(args.resume_from, 'resume state')
        st = torch.load(args.resume_from, map_location='cpu', weights_only=True)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        gen.set_state(st['gen_state'])
        torch.set_rng_state(st['torch_rng'])
        torch.cuda.set_rng_state_all(st['cuda_rng'])
        log, start_step, t_off = st['log'], int(st['step']) + 1, float(st['elapsed'])
        print(f'[{args.arch}] resumed from {args.resume_from} (saved at step {st["step"]}) -> continuing at step {start_step}')
        if args.stop_after and start_step > args.stop_after:
            # 测试 / 探测用：存档已越过 stop_after（进程在存档之后、退出之前被杀，例如 WSL 被拆）→ 直接退出，不多走一步
            print(f'[{args.arch}] resume state is already past stop_after={args.stop_after} - exiting without further steps')
            raise SystemExit(0)
    def save_verified(obj, path):
        # 写后即验（2026-12-02）：本机出现过多起"写入后数小时内、mtime 不变的静默损坏"。
        #   落盘的模型与续训状态写完后立即做全量 CRC；失败即中止，不让坏档被后续流程沿用。
        torch.save(obj, path)
        assert_zip_integrity(path, os.path.basename(path))

    model.train()
    for step in range(start_step, args.steps + 1):
        lr = lr_at(step)
        if args.optim == 'dmuon':
            # 两组按同一条调度曲线缩放：lr_at 给出的是 AdamW 组的调度值，比例 f = lr / args.lr，
            #   Muon 组取 muon_lr × f，AdamW 组取 args.lr × f
            opt.set_lr_fraction(lr / args.lr)
        else:
            for gp in opt.param_groups:
                gp['lr'] = lr
        opt.zero_grad()
        # v5.3: 梯度累积（--accum N：batch_size × N = 等效 batch，优化步数/LR 调度/Token 量均不变；
        #   宿主 GPU 争用时的显存对策。accum=1 时与原循环逐位等价）
        for _mi in range(args.accum):
            batch = next(it)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = model.forward_loss(batch[:, :-1], batch[:, 1:], fused_ce=True)
            if anchored:
                loss = loss + anchor_loss()
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            ms_step = ((time.time() - t0) + t_off) / step * 1000      # t_off：续训前已用的墙钟时间
            rec = {'step': step, 'loss': loss.item(), 'lr': lr,
                   'anchor': float(anchor_loss()), 'ms_per_step': ms_step}
            if args.optim == 'dmuon':
                rec['muon_lr'] = opt.param_groups[0]['lr']
            log.append(rec)
            print(f'[{args.arch}] step {step:5d} | loss {loss.item():.3f} | lr {lr:.2e} | {ms_step:.0f} ms/step')
        if step % args.eval_every == 0 or step == args.steps:
            vl = evaluate()
            log[-1]['val_loss'] = vl
            print(f'[{args.arch}]   >> val {vl:.4f} | ppl {math.exp(min(vl, 20)):.2f}')
            for l_ in eval_lengths:                     # v5.6-ML：训练窗长之外的周期验证（默认不执行）
                vl_l = evaluate(length=l_)
                log[-1]['val_loss_L%d' % l_] = vl_l
                print(f'[{args.arch}]   >> val @ {l_}: {vl_l:.4f} | ppl {math.exp(min(vl_l, 20)):.2f}')
        if args.save_every and step % args.save_every == 0 and step != args.steps:
            save_verified(model.state_dict(), os.path.join(args.out, f'model_step{step}.pt'))
            print(f'[{args.arch}]   checkpoint saved: model_step{step}.pt')
        if args.resume_every and step % args.resume_every == 0:
            rp = os.path.join(args.out, 'resume_latest.pt')
            save_verified({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step,
                           'gen_state': gen.get_state(), 'torch_rng': torch.get_rng_state(),
                           'cuda_rng': torch.cuda.get_rng_state_all(), 'log': [dict(r) for r in log],
                           'elapsed': (time.time() - t0) + t_off}, rp + '.tmp')
            os.replace(rp + '.tmp', rp)                 # 原子替换：崩溃也只会留下完整的旧档或完整的新档
            print(f'[{args.arch}]   resume state saved (step {step})')
        if args.stop_after and step >= args.stop_after:
            print(f'[{args.arch}] stop_after={args.stop_after} reached - exiting without final artifacts (test-only)')
            raise SystemExit(0)

    save_verified(model.state_dict(), os.path.join(args.out, 'model.pt'))
    json.dump({'arch': args.arch, 'params': n_params, 'log': log,
               'optim': args.optim,
               'seq_len': L, 'init_from': args.init_from, 'span_seed': args.span_seed, 'init_seed': args.init_seed,
               'val_at_init': val_at_init,
               'eval_lengths': eval_lengths,
               'optim_hparams': ({'muon_lr': args.muon_lr, 'momentum': args.muon_momentum, 'muon_wd': args.muon_wd,
                                  'ns_backend': args.ns_backend, 'adamw_lr': args.lr, 'adamw_betas': [0.9, 0.95],
                                  'adamw_wd': 0.01, 'source': 'DMuon v0.2.0 (X-Square-Robot), single-GPU wrapper dmuon_single.py'}
                                 if args.optim == 'dmuon' else {'lr': args.lr, 'betas': [0.9, 0.95], 'wd': 0.01, 'fused_adam': bool(args.fused_adam)})},
              open(os.path.join(args.out, 'train_log.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(f'[{args.arch}] done -> {args.out}/')


if __name__ == '__main__':
    main()
