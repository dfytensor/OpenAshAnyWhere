# -*- coding: utf-8 -*-
"""timing_lean2.py — 真实精简版模型（lean=True，FFN 已补足到等规模）的训练步耗时（只计时，不训练；每个候选一个进程，约 2 分钟）。
   用法：timing_lean2.py <layers> <kv_dim> <ffn_hidden>
   同进程交替：dmn（现状）| 候选 | GDN，8 轮 × 4 步完整训练步，取第 2–8 轮中位数。开关 = 生产配置（六个加速开关 + 融合 AdamW）。"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build, VOC, HID                               # noqa: E402
import open_ash_v3 as O                                            # noqa: E402
from open_ash_v3 import OpenASH_V3                                 # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2 and O._FUSE3
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
LAYERS, KV_DIM, FFN = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])


def build_lean(layers, kv_dim, ffn_hidden):
    m = OpenASH_V3(VOC, HID, 8, layers, max_seq_len=2048, model_flag='train',
                   use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                   decay_init=(0.0001, 0.35), decay_v_std=0.04,
                   kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                   kv_dim=kv_dim, kv_backend='delta_fla', kv_beta_init=4.0,
                   short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                   mem_heads=3, mem_force=True, ffn_hidden=ffn_hidden, kv_out_gdn=True,
                   kv_beta_tok=True, em_factor_r=192, use_read=False,
                   dm_state=True, dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
    m.pos_em = None
    return m


torch.manual_seed(2024)
m = build_lean(LAYERS, KV_DIM, FFN).to(DEV)
m.train()
m.ce_chunk = 1024
O._CE_BWD_CHUNK = 4096
torch.manual_seed(2024)
ref = build('v53dmn').to(DEV)
ref.train()
ref.ce_chunk = 1024
torch.manual_seed(2024)
gdn = build('gdn').to(DEV)
gdn.train()
if LAYERS == 5:
    grp = {}
    for n_, p_ in gdn.named_parameters():
        grp.setdefault('.'.join(n_.split('.')[:3]) if n_.count('.') >= 3 else n_, 0)
        grp['.'.join(n_.split('.')[:3]) if n_.count('.') >= 3 else n_] += p_.numel()
    print('GDN 参数分组：%s' % ' | '.join('%s %s' % (k, f'{v:,}') for k, v in sorted(grp.items())))

stream = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
st = torch.cat([d.long() for d in stream])
del stream
batch = torch.stack([st[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del st
X, Y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
del batch
AC = torch.autocast('cuda', dtype=torch.bfloat16)
OPT = {'dmn': torch.optim.AdamW(ref.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True),
       'cand': torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True),
       'GDN': torch.optim.AdamW(gdn.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)}
MM = {'dmn': ref, 'cand': m, 'GDN': gdn}


def run(tag, n=4):
    net, opt = MM[tag], OPT[tag]
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        with AC:
            loss, _ = net.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return loss.item()


NAMES = ['dmn', 'cand', 'GDN']
l0 = {t: run(t, 2) for t in NAMES}
torch.cuda.synchronize()
times = {t: [] for t in NAMES}
for r in range(8):
    for t in NAMES:
        torch.cuda.synchronize()
        t0 = time.time()
        run(t, 4)
        torch.cuda.synchronize()
        times[t].append((time.time() - t0) / 4 * 1e3)
med = {t: statistics.median(v[1:]) for t, v in times.items()}
n_c = sum(p.numel() for p in m.parameters())
print('=== 精简版 %d 层 × 键宽 %d，ffn_hidden %d：%s 参数 | 状态 %s + 侧记忆 %s ===' % (
    LAYERS, KV_DIM, FFN, f'{n_c:,}', f'{LAYERS * 8 * KV_DIM * KV_DIM:,}', f'{LAYERS * 4 * 96 * 96:,}'))
print('   两步后的 loss：' + ' | '.join('%s %.4f' % (t, l0[t]) for t in NAMES))
print('=== 完整训练步耗时（bs32×384 = 12288 token；同进程交替；第 2–8 轮中位数）===')
for t in NAMES:
    print('   %-4s %6.1f ms  每轮 %.1f–%.1f' % (t, med[t], min(times[t][1:]), max(times[t][1:])))
print('   候选：比 dmn 快 %+.1f ms（%+.1f%%）| 是 GDN 的 %.2f 倍' % (med['cand'] - med['dmn'], (med['cand'] / med['dmn'] - 1) * 100, med['cand'] / med['GDN']))
print('   dmn：是 GDN 的 %.2f 倍' % (med['dmn'] / med['GDN']))
print('峰值显存 %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('TIMING LEAN2 DONE')
