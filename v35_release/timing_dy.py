# -*- coding: utf-8 -*-
"""timing_dy.py — v53dy（dx + 满秩词嵌入，LEAN-2）的参数量、输入尺度与训练步耗时（只计时，不训练；GPU 空闲时约 3 分钟）。
   同进程交替：dmn | dx | dy | GDN，8 轮 × 4 步完整训练步，取第 2–8 轮中位数。开关 = 生产配置（六个加速开关 + 融合 AdamW）。"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2 and O._FUSE3
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
GDN_PARAMS = 106_293_052
NAMES = ['dmn', 'dx', 'dy', 'GDN']
ARCH = {'dmn': 'v53dmn', 'dx': 'v53dx', 'dy': 'v53dy', 'GDN': 'gdn'}
MM = {}
for k in NAMES:
    torch.manual_seed(2024)
    m = build(ARCH[k]).to(DEV)
    m.train()
    m.ce_chunk = 1024
    MM[k] = m
O._CE_BWD_CHUNK = 4096

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).cuda()
del stream
X, Y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
AC = torch.autocast('cuda', dtype=torch.bfloat16)


def groups(m):
    g = {}
    for n, p in m.named_parameters():
        k = ('词嵌入' if n.startswith('em.') else '输出头' if n.startswith('head_score') else 'FFN' if '.ffn.' in n
             else '码本' if 'state_em' in n or 'state_proj' in n else '记忆侧' if 'self_attention_linear' in n else '其他')
        g[k] = g.get(k, 0) + p.numel()
    return g


for k in ('dx', 'dy'):
    m = MM[k]
    tot = sum(p.numel() for p in m.parameters())
    g = groups(m)
    with torch.no_grad():
        e = m.em(ids[:, :64])
    print('%s：%s | 参数 %s（GDN 的 %.1f%%）| %s | 初始化时词嵌入输出 std %.4f（em.weight std %.4f）' % (
        k, type(m.em).__name__, f'{tot:,}', tot / GDN_PARAMS * 100,
        ' | '.join('%s %s(%.1f%%)' % (a, f'{v / 1e6:.1f}M', v / tot * 100) for a, v in sorted(g.items(), key=lambda x: -x[1])),
        e.float().std().item(), m.em.weight.float().std().item()))
print('dmn：%s | 参数 %s' % (type(MM['dmn'].em).__name__, f"{sum(p.numel() for p in MM['dmn'].parameters()):,}"))
print('GDN：%s | 参数 %s' % (type(MM['GDN'].model.model.embeddings).__name__, f"{sum(p.numel() for p in MM['GDN'].parameters()):,}"))

OPT = {k: torch.optim.AdamW(MM[k].parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True) for k in NAMES}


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


l0 = {k: run(k, 2) for k in NAMES}
torch.cuda.synchronize()
times = {k: [] for k in NAMES}
for r in range(8):
    for k in NAMES:
        torch.cuda.synchronize()
        t0 = time.time()
        run(k, 4)
        torch.cuda.synchronize()
        times[k].append((time.time() - t0) / 4 * 1e3)
med = {k: statistics.median(v[1:]) for k, v in times.items()}
print()
print('=== 完整训练步耗时（bs32×384 = 12288 token；同进程交替；第 2–8 轮中位数）===')
for k in NAMES:
    print('   %-4s %6.1f ms  每轮 %.1f–%.1f  | 两步后的 loss %.4f' % (k, med[k], min(times[k][1:]), max(times[k][1:]), l0[k]))
print('   dy：比 dx %+.1f ms（%+.1f%%）| 比 dmn %+.1f ms（%+.1f%%）| 是 GDN 的 %.2f 倍（dx %.2f 倍，dmn %.2f 倍）' % (
    med['dy'] - med['dx'], (med['dy'] / med['dx'] - 1) * 100, med['dy'] - med['dmn'], (med['dy'] / med['dmn'] - 1) * 100,
    med['dy'] / med['GDN'], med['dx'] / med['GDN'], med['dmn'] / med['GDN']))
print('峰值显存 %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('TIMING DY DONE')
