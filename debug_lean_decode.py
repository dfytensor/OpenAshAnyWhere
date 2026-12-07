# -*- coding: utf-8 -*-
"""debug_lean_decode.py — 精简版 dx 的解码一致性为什么是 96.97%：与 dmn 同场对照（随机初始化），分 bf16（链的环境）与
   fp32（不开加速开关、不用 autocast，官方 bench 的口径）两种配置；并列出不一致位置上的 top-2 间隔。约 1.5 分钟。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 257] for i in range(1000, 1000 + 8 * 503, 503)]).cuda()
P, T = 128, 128


@torch.no_grad()
def run(m, use_ac, tag):
    m.eval()
    ctx = AC if use_ac else torch.autocast('cuda', enabled=False)

    def fwd(x, st=None, pos=0):
        with ctx:
            return m(x, st, pos)[0]
    full = fwd(ids[:, :-1])
    with ctx:
        _, st = m(ids[:, :P], None, 0)
    outs = []
    for t in range(T):
        with ctx:
            lo, st = m(ids[:, P + t:P + t + 1], st, P + t)
        outs.append(lo)
    dec = torch.cat(outs, 1)
    a, b = full[:, P:P + T].float(), dec.float()
    diff = (a != b)
    top2 = a.topk(2, dim=-1).values
    margin = (top2[..., 0] - top2[..., 1])
    dis = a.argmax(-1) != b.argmax(-1)
    md = margin[dis]
    print('%-34s |Δ| 均值 %.2e（logits std %.3e 的 %.2f%%）最大 %.2e | 逐位相同 %.2f%% | argmax 一致 %.2f%% | 不一致位置的 top-2 间隔：中位数 %.2e（全部位置的中位数 %.2e）| 间隔 > 1e-3 的位置里不一致 %d 个' % (
        tag, (a - b).abs().mean().item(), b.std().item(), (a - b).abs().mean().item() / b.std().item() * 100, (a - b).abs().max().item(),
        (~diff).float().mean().item() * 100, (~dis).float().mean().item() * 100,
        md.median().item() if md.numel() else float('nan'), margin.median().item(), int((dis & (margin > 1e-3)).sum().item())))
    # 逐步：不一致集中在解码的前几步（边界 / 状态传递问题）还是均匀分布（舍入噪声）
    per = dis.float().mean(dim=0)
    print('      逐步不一致率：前 8 步 %s | 第 64 步 %.3f | 第 128 步 %.3f | 均值 %.3f' % (
        ' '.join('%.3f' % v for v in per[:8].tolist()), per[63].item(), per[127].item(), per.mean().item()))


for arch in ('v53dx', 'v53dmn'):
    torch.manual_seed(2024)
    m = build(arch).cuda()
    run(m, True, '%s bf16 autocast（链的环境）' % arch)
    O._TRITON_FUSE2, O._FUSE_FLAPACK, O._FUSE3, O._FLA_BF16_IN = False, False, False, False
    run(m, False, '%s fp32，不开加速开关（bench 口径）' % arch)
    O._TRITON_FUSE2, O._FUSE_FLAPACK, O._FUSE3, O._FLA_BF16_IN = True, True, True, True
    del m
    torch.cuda.empty_cache()
print('DEBUG LEAN DECODE DONE')
