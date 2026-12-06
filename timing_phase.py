# -*- coding: utf-8 -*-
"""timing_phase.py — 一步训练里 CPU 发射时间与墙钟的关系（不带剖析器，约 1.5 分钟）。回答：前向是不是发射受限。
   每个 Phase 量两个数：issue = 调用返回时的时间差（CPU 把 kernel 发完就返回，不等 GPU），wall = 之后 synchronize 的时间差。
   issue ≈ wall → 这一段是 CPU 发射受限（GPU 有空隙）；wall ≫ issue → GPU 受限。
"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
win = torch.stack([stream[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del stream
X, Y = win[:, :-1].contiguous(), win[:, 1:].contiguous()
del win
AC = torch.autocast('cuda', dtype=torch.bfloat16)
print('flags: CEB=%s TF=%s FP=%s FB=%s CG=%s' % (O._CE_BF16_BWD, O._TRITON_FUSE, O._FUSE_FLAPACK, O._FLA_BF16_IN, O._CE_BF16_GEMM))
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
rows = []
for it in range(12):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    t1 = time.perf_counter()
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    t2 = time.perf_counter()
    loss.backward()
    t3 = time.perf_counter()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    t4 = time.perf_counter()
    opt.step()
    t5 = time.perf_counter()
    torch.cuda.synchronize()
    t6 = time.perf_counter()
    rows.append([(b - a) * 1e3 for a, b in ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5), (t0, t6), (t5, t6))])
r = [statistics.median(x[i] for x in rows[3:]) for i in range(7)]
print('中位数（第 4–12 步）：zero_grad issue %.1f | 前向 issue %.1f | 反向 issue %.1f | 裁剪 issue %.1f | AdamW issue %.1f | 整步墙钟 %.1f ms | 最后的 synchronize %.1f ms' % tuple(r))
print('解读：前向 issue 如果接近它自己的 GPU 时间（约 80–97 ms）就是 GPU 受限，明显更大就是 CPU 发射受限；'
      '反向 issue 小而整步墙钟大 = 反向是 GPU 受限，CPU 发完后在等 GPU。')
# 只跑前向：issue 与 wall
for _ in range(3):
    with AC:
        m.forward_loss(X, Y, fused_ce=True)
torch.cuda.synchronize()
a, b = [], []
for it in range(8):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with AC:
        m.forward_loss(X, Y, fused_ce=True)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    a.append((t1 - t0) * 1e3)
    b.append((t2 - t0) * 1e3)
print('只跑前向（不带反向）：issue 中位数 %.1f ms | 墙钟 %.1f ms | 逐次 issue %s' % (statistics.median(a[2:]), statistics.median(b[2:]), ' '.join('%.0f' % x for x in a)))
# 只跑反向的 GPU 时间：先做一次前向，再计时 backward + sync
torch.cuda.synchronize()
with AC:
    loss, _ = m.forward_loss(X, Y, fused_ce=True)
torch.cuda.synchronize()
t0 = time.perf_counter()
loss.backward()
t1 = time.perf_counter()
torch.cuda.synchronize()
t2 = time.perf_counter()
print('反向（单独一次）：issue %.1f ms | 墙钟 %.1f ms' % ((t1 - t0) * 1e3, (t2 - t0) * 1e3))
print('TIMING PHASE DONE')
