# -*- coding: utf-8 -*-
"""param_budget.py — 旗舰 v53dms 的参数预算拆分（CPU 构建，不占 GPU）：注意力内各部件 / FFN / 其余"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build

torch.manual_seed(2024)
m = build('v53dms')
cats = {}
for n, p in m.named_parameters():
    parts = n.split('.')
    if 'self_attention_linear' in n:
        leaf = parts[-2] if parts[-1] in ('weight', 'bias') else parts[-1]
        key = 'attn.' + leaf
    elif '.ffn' in n:
        key = 'ffn'
    else:
        key = 'other.' + '.'.join(parts[:-1])
    cats[key] = cats.get(key, 0) + p.numel()
tot = sum(cats.values())
dm = sum(v for k, v in cats.items() if k.startswith('attn.dm_'))
attn = sum(v for k, v in cats.items() if k.startswith('attn.'))
ffn = cats.get('ffn', 0)
emb = sum(v for k, v in cats.items() if k.startswith('other.embed') or k.startswith('other.tok_embeddings'))
print('total params: %d' % tot)
print('  attention (all): %d (%.1f%%)' % (attn, attn / tot * 100))
print('  side memory (dm_*): %d (%.1f%%)' % (dm, dm / tot * 100))
print('  ffn: %d (%.1f%%)' % (ffn, ffn / tot * 100))
print('  embedding/head: %d (%.1f%%)' % (emb, emb / tot * 100))
print()
print('--- side memory tensors ---')
for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
    if k.startswith('attn.dm_'):
        print('  %-44s %9d' % (k, v))
print('--- top tensors ---')
for k, v in sorted(cats.items(), key=lambda kv: -kv[1])[:14]:
    print('  %-44s %9d  %5.1f%%' % (k, v, v / tot * 100))
