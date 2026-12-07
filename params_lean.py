# -*- coding: utf-8 -*-
"""params_lean.py — 精简版各候选几何的参数量（只在 CPU 上构造模型，不占 GPU；约 1 分钟）。
   FFN 的定尺：精简版总参数 ≤ GDN（106,293,052）− 10 万；专家隐层向下取 64 的倍数。
   顺带打印 GDN 的参数去向（FLA 的 GatedDeltaNetForCausalLM，5 层）。"""
import sys

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch                                                      # noqa: E402
from train_ab import build, VOC, HID                              # noqa: E402
from open_ash_v3 import OpenASH_V3                                # noqa: E402

GDN_PARAMS = 106_293_052
TARGET = GDN_PARAMS - 100_000


def build_lean(layers, kv_dim, ffn_hidden):
    return OpenASH_V3(VOC, HID, 8, layers, max_seq_len=2048, model_flag='train',
                      use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                      decay_init=(0.0001, 0.35), decay_v_std=0.04,
                      kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                      kv_dim=kv_dim, kv_backend='delta_fla', kv_beta_init=4.0,
                      short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                      mem_heads=3, mem_force=True, ffn_hidden=ffn_hidden, kv_out_gdn=True,
                      kv_beta_tok=True, em_factor_r=192, use_read=False,
                      dm_state=True, dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)


def groups(m):
    g = {}
    for n, p in m.named_parameters():
        k = ('词嵌入' if n.startswith('em.') else '输出头' if n.startswith('head_score') else 'FFN' if '.ffn.' in n
             else '码本' if 'state_em' in n or 'state_proj' in n else '主记忆' if 'self_attention_linear' in n else '其他')
        g[k] = g.get(k, 0) + p.numel()
    return g


torch.manual_seed(2024)
for layers, kv in [(4, 256), (5, 256), (5, 240), (6, 256), (7, 240), (7, 256)]:
    torch.manual_seed(2024)
    m0 = build_lean(layers, kv, 1792)
    m0.pos_em = None
    p0 = sum(p.numel() for p in m0.parameters())
    f0 = sum(p.numel() for n, p in m0.named_parameters() if '.ffn.' in n)
    eh = int((896 * (TARGET - (p0 - f0)) / f0) // 64 * 64)
    torch.manual_seed(2024)
    m = build_lean(layers, kv, 2 * eh)
    m.pos_em = None
    tot = sum(p.numel() for p in m.parameters())
    g = groups(m)
    st = layers * 8 * kv * kv + layers * 4 * 96 * 96
    print('%d 层 × 键宽 %d：总参数 %s（GDN 的 %.1f%%）| 专家隐层 %d（ffn_hidden %d）| FFN %.1f%% | 码本 %.1f%% | 主记忆+侧记忆 %.1f%% | 词嵌入+输出头 %.1f%% | 状态 %s（dmk %s）' % (
        layers, kv, f'{tot:,}', tot / GDN_PARAMS * 100, eh, 2 * eh, g['FFN'] / tot * 100, g['码本'] / tot * 100,
        g['主记忆'] / tot * 100, (g['词嵌入'] + g['输出头']) / tot * 100, f'{st:,}', f'{7 * 8 * 240 * 240 + 7 * 4 * 96 * 96:,}'))
    if layers == 5 and kv == 256:
        print('   分组：%s' % ' | '.join('%s %s' % (k, f'{v:,}') for k, v in sorted(g.items(), key=lambda x: -x[1])))

torch.manual_seed(2024)
g = build('gdn')
tot = sum(p.numel() for p in g.parameters())
emb = sum(p.numel() for n, p in g.named_parameters() if 'embed_tokens' in n)
ffn = sum(p.numel() for n, p in g.named_parameters() if 'feed_forward' in n)
mix = sum(p.numel() for n, p in g.named_parameters() if '.mixer.' in n)
print('GDN：总参数 %s | 词嵌入 %s（%.1f%%）| FFN %s（%.1f%%）| 记忆（mixer）%s（%.1f%%）| 其余 %s' % (
    f'{tot:,}', f'{emb:,}', emb / tot * 100, f'{ffn:,}', ffn / tot * 100, f'{mix:,}', mix / tot * 100, f'{tot - emb - ffn - mix:,}'))
print('GDN 配置：%s' % {k: getattr(g.model.config, k, None) for k in ('num_hidden_layers', 'hidden_size', 'num_heads', 'head_k_dim', 'head_v_dim', 'intermediate_size', 'tie_word_embeddings', 'expand_v')})
torch.manual_seed(2024)
d = build('v53dmn')
tot = sum(p.numel() for p in d.parameters())
print('dmn：总参数 %s | 分组：%s' % (f'{tot:,}', ' | '.join('%s %s(%.1f%%)' % (k, f'{v:,}', v / tot * 100) for k, v in sorted(groups(d).items(), key=lambda x: -x[1]))))
print('PARAMS LEAN DONE')
