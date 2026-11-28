# -*- coding: utf-8 -*-
"""decay_heads2.py — kv_loga 原始值：dms@80k（训练后）vs 全新构建（初始化）"""
import sys

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, r'/mnt/f/OpenASH2605')
from train_ab import build

torch.manual_seed(2024)
m = build('v53dms')
print('全新构建 v53dms 的 kv_loga（第 0 层 / 第 3 层）：')
for L in (0, 3):
    print('  L%d' % L, ' '.join('%+.4f' % v for v in m.decoder_layers[L].self_attention_linear.kv_loga.detach().tolist()))
print('训练后 dms@80k 的 kv_loga：')
sd = torch.load('/mnt/f/OpenASH2605/full_v53dms_80k/model.pt', map_location='cpu', weights_only=True)
sd40 = torch.load('/mnt/f/OpenASH2605/full_v53dms_40k/model.pt', map_location='cpu', weights_only=True)
for L in (0, 3):
    print('  L%d 80k' % L, ' '.join('%+.4f' % v for v in sd['decoder_layers.%d.self_attention_linear.kv_loga' % L].tolist()))
    print('  L%d 40k' % L, ' '.join('%+.4f' % v for v in sd40['decoder_layers.%d.self_attention_linear.kv_loga' % L].tolist()))
# 同样对照 dme@80k（无门控侧记忆版）与 f1
for tag, p in (('dme@80k', '/mnt/f/OpenASH2605/full_v53dme_80k/model.pt'),
               ('f1@40k ', '/mnt/f/OpenASH2605/full_v53f1_40k/model.pt')):
    s = torch.load(p, map_location='cpu', weights_only=True)
    print('%s L0' % tag, ' '.join('%+.4f' % v for v in s['decoder_layers.0.self_attention_linear.kv_loga'].tolist()))
