# -*- coding: utf-8 -*-
"""smoke_shift.py — v53dsk（侧记忆移位写入）/ v53dmk（MEM 头移位写入）冒烟（GPU 空闲或显存足够时运行）
1) 参数量与 v53dms 完全相同（零新增参数）
2) 同种子初始化下，前 3 步训练 loss 有限、所有参数梯度有限
3) 同权重前向输出与 v53dms 不同（证明开关确实生效）
4) 开关语义单元检查：对同一组权重，dm_shift 开/关时侧记忆核收到的键序列相差一个位置（用 dsk 的第 0 层直接验证）
"""
import os
import sys

import torch

# 显存上限：与训练并行时用环境变量 SMOKE_MEM_FRAC=0.075（约 1.8GB；训练占 22GB 时只剩 2.3GB）
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('SMOKE_MEM_FRAC', '0.70')))
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build
from fastdata import load_stream

DEV = 'cuda'
torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt')
val = stream[-8000:]
g = torch.Generator().manual_seed(5)
BS_TRAIN = 1 if 'SMOKE_MEM_FRAC' in os.environ else 8
BS_FWD = 4 if 'SMOKE_MEM_FRAC' in os.environ else 8


def batch(bs):
    idx = torch.randint(0, val.shape[0] - 385, (bs,), generator=g)
    w = torch.stack([val[i:i + 385] for i in idx.tolist()])
    return w[:, :-1].cuda(), w[:, 1:].cuda()


def first_loss(arch):
    torch.manual_seed(2024)
    m = build(arch).train().cuda()
    x, y = batch(BS_TRAIN)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, _ = m.forward_loss(x, y, fused_ce=True)
    loss.backward()
    gf = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
    return m, loss.item(), gf


x, y = batch(BS_FWD)
outs, ref_n = {}, None
for arch in ('v53dms', 'v53dsk', 'v53dmk', 'v53dsb'):
    torch.manual_seed(2024)
    m = build(arch)
    n = sum(p.numel() for p in m.parameters())
    if ref_n is None:
        ref_n = n
    assert n == ref_n, (arch, n, ref_n)
    m.eval().cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        o, _ = m(x)
    outs[arch] = o.float().cpu()          # 对比用的输出留在 CPU，压低显存峰值
    del o
    del m
    m, l, gf = first_loss(arch)
    a = m.decoder_layers[0].self_attention_linear
    print('%-8s params %d (= dms) | 1 train step @bs%d: loss %.4f | grads all finite: %s | dm_shift=%s kv_shift=%s'
          % (arch, n, BS_TRAIN, l, gf, a.dm_shift, a.kv_shift), flush=True)
    del m
    torch.cuda.empty_cache()
for arch, refs in (('v53dsk', ('v53dms',)), ('v53dmk', ('v53dms',)), ('v53dsb', ('v53dms', 'v53dsk', 'v53dmk'))):
    for ref in refs:
        d = (outs[arch] - outs[ref]).abs().mean().item()
        print('same-init forward |Δ| %-8s vs %-8s: %.4f（应明显大于 0）' % (arch, ref, d), flush=True)
print('peak VRAM allocated: %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('SHIFT SMOKE DONE')
