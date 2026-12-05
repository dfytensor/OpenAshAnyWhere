# -*- coding: utf-8 -*-
"""param_breakdown_dmk.py — v53dmk 的参数分布（按部件汇总），供架构图标注。CPU 即可。"""
import collections
import re
import sys

sys.path.insert(0, r'F:\OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from train_ab import build

torch.manual_seed(2024)
m = build('v53dmk')
groups = collections.OrderedDict([
    ('词嵌入（因子化 E 23004×192 + P 192×768）', r'^em\.'),
    ('输出头 head_score（768 → 23004，不与词嵌入绑定）', r'^head_score'),
    ('位置嵌入 pos_em（2048 × 768）', r'^pos_em'),
    ('每层·码本 state_em + state_proj（23004×64 → 768）', r'state_em|state_proj'),
    ('每层·衰减最大值通道（combined + 融合系数 + decay）', r'combined|head_linear|alpha|decay_v|decay_b|em_scale'),
    ('每层·短卷积', r'short_conv|conv_gate'),
    ('每层·主记忆 写入侧（q_proj / k_extra_proj / β）', r'q_proj|k_extra_proj|kv_beta|kv_loga'),
    ('每层·主记忆 读出侧（W_out_state / aux / 输出门 / kv_out）', r'W_out_state|o_read|o_mix|o_norm_w|kv_g_proj|kv_out'),
    ('每层·侧记忆（dm_k/q/v/o + 门控衰减 + 路由）', r'\bdm_'),
    ('每层·MoE-FFN（2 专家 × 896 + 路由）', r'ffn|router'),
    ('每层·Norm', r'norm'),
])
tot = collections.OrderedDict((k, 0) for k in groups)
other = collections.Counter()
allp = 0
for name, p in m.named_parameters():
    allp += p.numel()
    for k, pat in groups.items():
        if re.search(pat, name):
            tot[k] += p.numel()
            break
    else:
        other[name] += p.numel()
print('总参数 %d' % allp)
for k, v in tot.items():
    print('%-52s %12s  %5.1f%%' % (k, '{:,}'.format(v), v / allp * 100))
if other:
    print('未归类:', dict(other))
# 状态规模（解码时每 token 携带）
att = m.decoder_layers[0].self_attention_linear
H, KD, MH, DH, SD, HID = att.heads, att.kv_dh, att.mem_heads, att.d_head, att.dm_dim, m.decoder_layers[0].norm1.weight.shape[0]
VOC = m.head_score.out_features
main_mem = MH * KD * KD
main_wr = (H - MH) * KD * KD
side = att.dm_heads * att.dm_dim * att.dm_dim
per_layer = main_mem + main_wr + side + DH * H + DH * H * 3
print('每层携带状态：主记忆 MEM 头 %s + WRITE 头 %s + 侧记忆 %s + 最大值状态 %d + 卷积缓冲 %d = %s 个浮点数' % (
    '{:,}'.format(main_mem), '{:,}'.format(main_wr), '{:,}'.format(side), DH * H, DH * H * 3, '{:,}'.format(per_layer)))
print('全模型携带状态 ≈ %.2f MB（fp32，不含移位键与 norm）' % (per_layer * len(m.decoder_layers) * 4 / 1e6))
ffn = m.decoder_layers[0].ffn
print('结构：词表 %d | 隐维 %d | 层数 %d | 头 %d × %d | 主记忆键宽 %d（身份 %d + 学习 %d）| MEM 头 %d / WRITE 头 %d | 侧记忆 %d 头 × %d | 短卷积核 %d | FFN 专家 %d × %d（top-%d，全部激活）| 位置嵌入 %d 行' % (
    VOC, HID, len(m.decoder_layers), H, DH, KD, DH, KD - DH, MH, H - MH, att.dm_heads, SD,
    m.decoder_layers[0].short_conv.kernel_size[0], len(ffn.experts), ffn.experts[0].ffn1.out_features, ffn.topk, m.pos_em.num_embeddings))
