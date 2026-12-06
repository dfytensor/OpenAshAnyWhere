# -*- coding: utf-8 -*-
"""diag_pack_cond.py — 只读诊断：dmk 的第一层里，v5.4-FP 的启用条件逐项取值。须设 OPENASH_TRITON_FUSE=1。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build
import open_ash_v3 as O

torch.manual_seed(2024)
m = build('v53dmk').cuda()
lay = m.decoder_layers[0].self_attention_linear
with torch.autocast('cuda', dtype=torch.bfloat16):
    x = torch.randn(2, 16, 768, device='cuda')
    ids = torch.randint(1, 6000, (2, 16), device='cuda')
    c_raw = lay.state_em(ids)
    if lay.state_proj is not None:
        c_raw = lay.state_proj(c_raw)
    c_tok = c_raw.view(2, 16, lay.d_head, lay.heads).permute(0, 2, 1, 3) * lay.em_scale
    log_a = (-torch.nn.functional.softplus(lay.kv_loga)).view(1, -1, 1).expand(2, lay.heads, 16)
conds = {
    '_FUSE_FLAPACK': O._FUSE_FLAPACK,
    '_use_fused(c_tok)': O._use_fused(c_tok),
    'kv_norm_keys': lay.kv_norm_keys,
    'kv_beta is not None': lay.kv_beta is not None,
    'kv_beta_tok': lay.kv_beta_tok,
    'not pos_mod': not getattr(lay, 'pos_mod', False),
    'not kv_q_l2norm': not lay.kv_q_l2norm,
    'kv_value_proj is None': lay.kv_value_proj is None,
    'kv_v_dim ok': not (lay.kv_v_dim is not None and lay.kv_v_dim > lay.kv_dh),
    'kv_dh >= d_head': lay.kv_dh >= lay.d_head,
    "backend == delta_fla": lay.kv_backend == 'delta_fla',
    'c_tok fp32': c_tok.dtype == torch.float32,
    'log_a fp32': log_a.dtype == torch.float32,
}
for k, v in conds.items():
    print('  %-24s %s' % (k, v))
print('_pack =', all(conds.values()))
print('c_tok dtype', c_tok.dtype, '| state_proj', type(lay.state_proj).__name__, '| kv_dh', lay.kv_dh, '| d_head', lay.d_head,
      '| mem_heads', lay.mem_heads, '| kv_shift', lay.kv_shift, '| state_split', lay.state_split, '| kv_v_dim', lay.kv_v_dim)
print('DIAG PACK COND DONE')
