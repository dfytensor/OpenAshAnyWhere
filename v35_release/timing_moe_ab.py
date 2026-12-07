# -*- coding: utf-8 -*-
"""timing_moe_ab.py — MoE 全选中快路径的同进程 A/B（dmk，bs32×384，交替 8 轮 × 4 步；约 2 分钟）。"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE2 and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._CE_BF16_BWD and O._TRITON_FUSE
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
m.ce_chunk = 1024
O._CE_BWD_CHUNK = 4096
X = torch.randint(0, 23000, (32, 384), device=DEV)
Y = torch.randint(0, 23000, (32, 384), device=DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)


def run(fast, n=4):
    for lay in m.decoder_layers:
        lay.ffn.fast_all_selected = fast
    for _ in range(n):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


for f in (True, False, True, False):
    run(f, 2)
torch.cuda.synchronize()
times = {True: [], False: []}
for r in range(8):
    for f in (False, True):
        t = time.time()
        run(f, 4)
        torch.cuda.synchronize()
        times[f].append((time.time() - t) / 4 * 1e3)
a, b = statistics.median(times[False][1:]), statistics.median(times[True][1:])
print('通用路径 %.1f ms（每轮 %.1f–%.1f）| 快路径 %.1f ms（每轮 %.1f–%.1f）| 差 %+.1f ms（%+.1f%%）' % (
    a, min(times[False][1:]), max(times[False][1:]), b, min(times[True][1:]), max(times[True][1:]), b - a, (b / a - 1) * 100))
print('TIMING MOE AB DONE')
