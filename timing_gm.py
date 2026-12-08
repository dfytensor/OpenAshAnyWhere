# -*- coding: utf-8 -*-
"""timing_gm.py — GM-1（GDN 主干 + MEM 头，v53… 'gdnm'）对官方 GDN、dy 的同进程交替计时（只计时，不训练；GPU 空闲时约 4 分钟）。
   开关 = 生产配置（八个加速开关 + 融合 AdamW；GDN 与 gm 不受 OpenASH 的开关影响）。完整训练步，bs32×384。"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
NAMES = ['GDN', 'gm', 'dy']
ARCH = {'GDN': 'gdn', 'gm': 'gdnm', 'dy': 'v53dy'}
MM = {}
for k in NAMES:
    torch.manual_seed(2024)
    m = build(ARCH[k]).to(DEV)
    m.train()
    if hasattr(m, 'ce_chunk'):
        m.ce_chunk = 1024
    MM[k] = m
    print('%-4s 参数 %s' % (k, f'{sum(p.numel() for p in m.parameters()):,}'))
O._CE_BWD_CHUNK = 4096

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).cuda()
del stream
X, Y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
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
peak = {}
for r in range(8):
    for k in NAMES:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        run(k, 4)
        torch.cuda.synchronize()
        times[k].append((time.time() - t) / 4 * 1e3)
        peak[k] = max(peak.get(k, 0), torch.cuda.max_memory_allocated() / 1e9)
med = {k: statistics.median(v[1:]) for k, v in times.items()}
print()
print('=== 完整训练步耗时（bs32×384 = 12288 token；同进程交替；第 2–8 轮中位数）===')
for k in NAMES:
    print('   %-4s %6.1f ms  每轮 %.1f–%.1f  | 两步后的 loss %.4f | 峰值显存 %.2f GB' % (k, med[k], min(times[k][1:]), max(times[k][1:]), l0[k], peak[k]))
print('   gm：比 GDN %+.1f ms（%+.1f%%，是 GDN 的 %.2f 倍）| 比 dy %+.1f ms' % (
    med['gm'] - med['GDN'], (med['gm'] / med['GDN'] - 1) * 100, med['gm'] / med['GDN'], med['gm'] - med['dy']))
print('TIMING GM DONE')
