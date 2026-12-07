# -*- coding: utf-8 -*-
"""timing_lean.py — 「精简版」候选几何的参数量与训练步耗时（只计时，不训练；每个候选一个进程，约 2 分钟）。
   用法：timing_lean.py <layers> <kv_dim>
   精简版 = dmn 去掉 ① 衰减最大值通道（衰减扫描 + gen_model + combined 投影 + aux 读出），保留身份码本（键要用）、
   MEM 头 × 3 + WRITE 头 × 5（v = k̂ 对称写入，MEM 头移位）、侧记忆 4 头 × 96。省下的参数全部给 FFN（等规模 ≤ GDN 106.3M）。
   模型代码此时还没有精简开关：这里按 dmn 的配置构造（层数 / 键宽 / FFN 可改），① 的部件照常构造但在计时里旁路成全零，
   aux 读出走现成的 pure_read=True。所以构造出的总参数 = 精简版参数 + ① 的死参数；FFN 按「精简版参数 ≤ 106.29M」定大小。
   同进程交替：dmn（现状）| 候选 | GDN，8 轮 × 4 步完整训练步，取第 2–8 轮中位数。开关 = 生产配置（六个加速开关 + 融合 AdamW）。"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build, VOC, HID                               # noqa: E402
import triton_ops as tops                                          # noqa: E402
import open_ash_v3 as O                                            # noqa: E402
from open_ash_v3 import OpenASH_V3                                 # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2 and O._FUSE3
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
LAYERS, KV_DIM = int(sys.argv[1]), int(sys.argv[2])
GDN_PARAMS = 106_293_052
TARGET = GDN_PARAMS - 100_000
DEAD = ('.combined', 'head_linear', 'alpha1', 'alpha2', 'alpha3', 'decay_v', 'decay_b', 'o_read', 'o_mix', 'kv_gate')


def build_lean(layers, kv_dim, ffn_hidden):
    m = OpenASH_V3(VOC, HID, 8, layers, max_seq_len=2048, model_flag='train',
                   use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                   decay_init=(0.0001, 0.35), decay_v_std=0.04,
                   kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                   kv_dim=kv_dim, kv_backend='delta_fla', kv_beta_init=4.0,
                   short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                   mem_heads=3, mem_force=True, ffn_hidden=ffn_hidden, kv_out_gdn=True,
                   kv_beta_tok=True, em_factor_r=192, use_read=False,
                   dm_state=True, dm_gate=True, kv_shift=True, no_pos=True, pure_read=True)
    return m


torch.manual_seed(2024)
m0 = build_lean(LAYERS, KV_DIM, 1792)


def n_lean(m):
    return sum(p.numel() for n, p in m.named_parameters() if not any(k in n for k in DEAD))


def n_ffn(m):
    return sum(p.numel() for n, p in m.named_parameters() if '.ffn.' in n)


p0, f0 = n_lean(m0), n_ffn(m0)
eh = 896
eh_new = int((eh * (TARGET - (p0 - f0)) / (p0 - f0)) // 64 * 64)       # FFN 参数与专家隐层宽成正比；向下取 64 的倍数
m = build_lean(LAYERS, KV_DIM, 2 * eh_new)
del m0
p_lean, f_lean = n_lean(m), n_ffn(m)
a0 = m.decoder_layers[0].self_attention_linear
state_main = LAYERS * 8 * KV_DIM * KV_DIM
state_side = LAYERS * 4 * 96 * 96
print('=== 候选 %d 层 × 键宽 %d：MEM 3 + WRITE 5（8 头）+ 侧记忆 4 × 96；无 ①，无 aux 读出 ===' % (LAYERS, KV_DIM))
print('   精简版参数 %s（GDN 的 %.1f%%）| FFN %s = %.1f%%（dmn 27.5%%）| 专家隐层 %d（dmn 896）| 主记忆状态 %s + 侧记忆 %s = %s（dmk 主 %s）' % (
    f'{p_lean:,}', p_lean / GDN_PARAMS * 100, f'{f_lean:,}', f_lean / p_lean * 100, eh_new,
    f'{state_main:,}', f'{state_side:,}', f'{state_main + state_side:,}', f'{7 * 8 * 240 * 240:,}'))
m = m.to(DEV)
m.train()
m.ce_chunk = 1024
O._CE_BWD_CHUNK = 4096

torch.manual_seed(2024)
ref = build('v53dmn').to(DEV)
ref.train()
ref.ce_chunk = 1024
gdn = build('gdn').to(DEV)
gdn.train()

stream = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
st = torch.cat([d.long() for d in stream])
del stream
batch = torch.stack([st[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del st
X, Y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
del batch
AC = torch.autocast('cuda', dtype=torch.bfloat16)
STATE = {'bypass': False}
_orig_decay, _orig_gen = tops.DecayScanFn.apply, tops.gen_model_fused


def decay_bypass(c, state, v, b):
    return torch.zeros_like(c) if STATE['bypass'] else _orig_decay(c, state, v, b)


def gen_bypass(*a, **k):
    if STATE['bypass']:
        e = a[4]
        return torch.zeros(e.shape, dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled() else e.dtype, device=e.device)
    return _orig_gen(*a, **k)


tops.DecayScanFn.apply = staticmethod(decay_bypass)
tops.gen_model_fused = gen_bypass
OPT = {'dmn': torch.optim.AdamW(ref.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True),
       'cand': torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True),
       'GDN': torch.optim.AdamW(gdn.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)}
MM = {'dmn': ref, 'cand': m, 'GDN': gdn}


def run(tag, n=4):
    net, opt = MM[tag], OPT[tag]
    STATE['bypass'] = tag == 'cand'
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        with AC:
            loss, _ = net.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return loss.item()


NAMES = ['dmn', 'cand', 'GDN']
for t in NAMES:
    run(t, 2)
torch.cuda.synchronize()
times = {t: [] for t in NAMES}
for r in range(8):
    for t in NAMES:
        torch.cuda.synchronize()
        t0 = time.time()
        run(t, 4)
        torch.cuda.synchronize()
        times[t].append((time.time() - t0) / 4 * 1e3)
STATE['bypass'] = False
med = {t: statistics.median(v[1:]) for t, v in times.items()}
print()
print('=== 完整训练步耗时（bs32×384 = 12288 token；同进程交替；第 2–8 轮中位数）===')
for t in NAMES:
    print('   %-4s %6.1f ms  每轮 %.1f–%.1f' % (t, med[t], min(times[t][1:]), max(times[t][1:])))
print('   候选：比 dmn 快 %+.1f ms（%+.1f%%）| 是 GDN 的 %.2f 倍' % (med['cand'] - med['dmn'], (med['cand'] / med['dmn'] - 1) * 100, med['cand'] / med['GDN']))
print('   dmn：是 GDN 的 %.2f 倍' % (med['dmn'] / med['GDN']))
print('峰值显存 %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('TIMING LEAN DONE')
