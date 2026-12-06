# -*- coding: utf-8 -*-
"""diag_dmk_anatomy.py — 只读：把 v53dmk 一层里的记忆结构、状态大小、参数分布打印出来（CPU 即可，约 20 秒）。
   用途：与 RWKV-7 / GDN-2 做架构对照时的事实依据。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build

m = build('v53dmk')
lay = m.decoder_layers[0]
a = lay.self_attention_linear
print('layers %d | hidden %d | heads %d x d_head %d' % (len(m.decoder_layers), a.combined.weight.shape[1], a.heads, a.d_head))
print('--- main memory (per layer) ---')
print('key width kv_dh %d = c-stream identity %d + learned extension %d' % (a.kv_dh, a.d_head, a.kv_dh - a.d_head))
print('mem_heads %d (zero decay, beta=1, shifted write, query = own key) | write_heads %d (static per-head decay, per-token beta)' % (
    a.mem_heads, a.heads - a.mem_heads))
dec = torch.exp(-torch.nn.functional.softplus(a.kv_loga)).tolist()
print('per-head decay per token:', ['%.4f' % x for x in dec], '(first %d = MEM heads forced to 1)' % a.mem_heads)
half = [float('inf') if x >= 1 else torch.log(torch.tensor(0.5)).item() / torch.log(torch.tensor(x)).item() for x in dec]
print('half-life in tokens:          ', ['inf' if x == float('inf') else '%.0f' % x for x in half])
print('main state per layer: %d heads x %d x %d = %s floats' % (a.heads, a.kv_dh, a.kv_dh, f'{a.heads * a.kv_dh * a.kv_dh:,}'))
print('--- side memory (per layer) ---')
dm_dim = a.dm_k.weight.shape[0] // a.dm_heads
print('dm_heads %d x dm_dim %d | gated: %s | state %s floats' % (a.dm_heads, dm_dim, a.dm_gate, f'{a.dm_heads * dm_dim * dm_dim:,}'))
print('side-memory decay per token (no input modulation, at dt_bias):',
      ['%.4f' % x for x in torch.exp(-torch.exp(a.dm_A_log) * torch.nn.functional.softplus(a.dm_dt_bias)).tolist()])
print('--- token-identity pathway ---')
print('state_em: vocab %d x dim %d (shared by all layers) | decay-scan state per layer: %d floats (the decayed running max e)' % (
    a.state_em.num_embeddings, a.state_em.embedding_dim, a.d_head * a.heads))
print('--- parameter count by component (one layer) ---')


def n(module):
    if isinstance(module, torch.Tensor):
        return module.numel()
    return sum(p.numel() for p in module.parameters())


tot = sum(p.numel() for p in m.parameters())
groups = {
    'combined + q_proj + k_extra + conv (input projections)': n(a.combined) + n(a.q_proj) + n(a.k_extra_proj) + (n(lay.short_conv) if lay.short_conv is not None else 0),
    'main-memory read-out (W_out_state, o_read, gates, norms)': n(a.W_out_state) + n(a.o_read) + sum(p.numel() for nm, p in a.named_parameters() if any(t in nm for t in ('o_mix', 'o_norm_w', 'kv_g_proj', 'kv_out_gate', 'kv_gate', 'kv_gamma', 'kv_beta', 'kv_loga'))),
    'side memory (dm_*)': sum(p.numel() for nm, p in a.named_parameters() if '.dm_' in nm or nm.startswith('dm_')),
    'gen_model (head_linear + alphas)': n(a.head_linear) + 3,
    'ffn (MoE, 2 experts)': n(lay.ffn),
    'norms': n(lay.norm1) + n(lay.norm2),
}
for k, v in groups.items():
    print('  %-58s %10s  (%.1f%% of one layer)' % (k, f'{v:,}', 100 * v / n(lay)))
print('one layer %s | whole model %s (embeddings + lm head: %s)' % (f'{n(lay):,}', f'{tot:,}', f'{tot - n(lay) * len(m.decoder_layers):,}'))
print('--- ffn / conv ---')
print('ffn: %s | experts %d | conv kernel %d' % (type(lay.ffn).__name__, len(lay.ffn.experts), lay.short_conv.kernel_size[0]))
print('DMK ANATOMY DONE')
