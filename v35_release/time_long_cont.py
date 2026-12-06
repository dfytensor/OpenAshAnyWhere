# -*- coding: utf-8 -*-
"""time_long_cont.py — 长序列续训的步速与显存实测（GPU 空闲时约 3 分钟；随机 token，不读数据）
   dmk（v53dmk，7 层）与 GDN（baseline_fla，5 层）各在 T = 384 / 1024 / 2048 下跑完整训练步
   （前向 + 反向 + 裁剪 + AdamW），每步约 10240 个 token（与 bs32×384 = 12288 同量级）。
   用途：给「dmk@160k 与 GDN@320k 各加一段长序列续训」估耗时，并确认 2048 不超显存。"""
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                      # noqa: E402
import open_ash_v3 as O                         # noqa: E402
from baseline_fla import build_gdn, FlaLMWrapper  # noqa: E402

assert O._CE_BF16_BWD and O._TRITON_FUSE, 'run with OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1'
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
TOK_PER_STEP = 10240
VOC = 6000                                   # 随机 token 的上界（词表不小于 6000 即可；这里只测步速与显存）


def bench(name, m, T):
    bs = max(1, TOK_PER_STEP // T)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-5, betas=(0.9, 0.95), weight_decay=0.01)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(1, VOC, (bs, T), device=DEV)
    y = torch.randint(1, VOC, (bs, T), device=DEV)

    def step():
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(x, y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(12):
        step()
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / 12
    peak = torch.cuda.max_memory_allocated() / 1e9
    print('%-4s T=%-4d bs=%-2d  %7.1f ms/step  %5d tokens/step  peak %.1f GB  -> 100M tokens: %.0f min' % (
        name, T, bs, ms, bs * T, peak, 100e6 / (bs * T) * ms / 1000 / 60))
    del opt, x, y
    torch.cuda.empty_cache()


for T in (384, 1024, 2048):
    torch.manual_seed(2024)
    m = build('v53dmk').to(DEV)
    bench('dmk', m, T)
    del m
    torch.cuda.empty_cache()
    torch.manual_seed(2024)
    g = FlaLMWrapper(build_gdn()).to(DEV)
    bench('gdn', g, T)
    del g
    torch.cuda.empty_cache()
print('TIME LONG CONT DONE')
