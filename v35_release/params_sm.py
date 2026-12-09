# -*- coding: utf-8 -*-
"""params_sm.py — SM-1（侧记忆升级）候选几何的参数量（只在 CPU 上构造模型，不占 GPU；约 1 分钟）。
   dy 的配置原样，改三样：侧记忆的头数与头宽（dm_heads × dm_dim；dy 是 4 × 96）、MoE 专家隐层（dy 是 1856）。
   等规模：总参数 ≤ GDN（106,293,052）。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import VOC, HID                                  # noqa: E402
from open_ash_v3 import OpenASH_V3                             # noqa: E402

GDN_PARAMS = 106_293_052


def build(dm_heads, dm_dim, eh):
    m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                   use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                   decay_init=(0.0001, 0.35), decay_v_std=0.04,
                   kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                   kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                   short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                   mem_heads=3, mem_force=True, ffn_hidden=2 * eh, kv_out_gdn=True,
                   kv_beta_tok=True, use_read=False,                 # 不设 em_factor_r = dy 的满秩词嵌入
                   dm_state=True, dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True,
                   dm_heads=dm_heads, dm_dim=dm_dim)
    m.pos_em = None
    return m


def fit(dm_heads, dm_dim):
    m0 = build(dm_heads, dm_dim, 1856)
    tot = sum(p.numel() for p in m0.parameters())
    per_eh = sum(p.numel() for n, p in m0.named_parameters() if '.ffn.' in n) / 1856.0
    eh = int(((GDN_PARAMS - 200_000) - (tot - per_eh * 1856)) / per_eh // 64 * 64)     # FFN 参数与专家隐层宽成正比；向下取 64 的倍数
    del m0
    m = build(dm_heads, dm_dim, eh)
    n = sum(p.numel() for p in m.parameters())
    side = sum(p.numel() for n_, p in m.named_parameters() if '.dm_' in n_)
    ffn = sum(p.numel() for p in m.ffn_parameters()) if hasattr(m, 'ffn_parameters') else sum(p.numel() for n_, p in m.named_parameters() if '.ffn.' in n_)
    st = 5 * (8 * 256 * 256 + dm_heads * dm_dim * dm_dim)
    return n, eh, side, ffn, st


print('%-26s %14s %6s | %10s %10s | %12s' % ('几何', '总参数', '专家', '侧记忆参数', 'FFN 参数', '状态/层(主+侧)'))
for name, (h, d) in (('dy（4 × 96，现行）', (4, 96)), ('4 × 256', (4, 256)), ('6 × 256', (6, 256)), ('8 × 256', (8, 256)), ('6 × 192', (6, 192))):
    n, eh, side, ffn, st = fit(h, d)
    print('%-26s %14s（%.1f%%） %6d | %10s %10s | %12s' % (name, f'{n:,}', n / GDN_PARAMS * 100, eh, f'{side:,}', f'{ffn:,}', f'{st:,}'))
m = build(4, 96, 1088)
n = sum(p.numel() for p in m.parameters())
print('对照臂（4 × 96，FFN 缩到 1088）%s（%.1f%%）' % (f'{n:,}', n / GDN_PARAMS * 100))
print('参照：GDN 每层的内容状态 %s；dy 每层侧记忆状态 %s' % (f'{6 * 256 * 512:,}', f'{4 * 96 * 96:,}'))
print('PARAMS SM DONE')
