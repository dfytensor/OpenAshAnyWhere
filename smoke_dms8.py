# -*- coding: utf-8 -*-
"""smoke_dms8.py — v53dms8（侧记忆 8头×96 + FFN 1280）冒烟测试（GPU 空闲时运行）
1) 参数量与预算：对 GDN 106,293,052；侧记忆 / FFN 占比
2) 训练步显存峰值与步时：bs32 × 384，对照 v53dms（同批次数值无关，只看资源）
3) 梯度：新增的第 5–8 个侧记忆头的参数必须拿到非零梯度
4) 解码路径：prefill 128 + 逐 token 128 步 对 整段前向；携带状态的结构与字节数
"""
import sys
import time

import torch
import torch.nn.functional as F

torch.cuda.set_per_process_memory_fraction(0.88)
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build
from fastdata import load_stream

DEV = 'cuda'
GDN = 106293052
torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt')      # CPU，小数据集
val = stream[-8000:]
free, total = torch.cuda.mem_get_info()
print('GPU free %.1f GB of %.1f GB' % (free / 1e9, total / 1e9))


def batch(bs, g):
    idx = torch.randint(0, val.shape[0] - 385, (bs,), generator=g)
    w = torch.stack([val[i:i + 385] for i in idx.tolist()])
    return w[:, :-1].cuda(), w[:, 1:].cuda()


def head_rows(grad, heads, n_new):
    """dm_k/q/v/o 的权重按 [head*dim] 分块，返回前 4 头与后 n_new 头的梯度范数"""
    dim = grad.shape[0] // heads
    old = grad[:dim * (heads - n_new)].norm().item()
    new = grad[dim * (heads - n_new):].norm().item()
    return old, new


for arch in ('v53dms', 'v53dms8'):
    torch.manual_seed(2024)
    m = build(arch)
    n = sum(p.numel() for p in m.parameters())
    dm = sum(p.numel() for nm, p in m.named_parameters() if '.dm_' in nm)
    ffn = sum(p.numel() for nm, p in m.named_parameters() if '.ffn' in nm)
    a = m.decoder_layers[0].self_attention_linear
    print('%-8s params %d = %.2f%% of GDN | side memory %d (%.1f%%) | ffn %d (%.1f%%) | dm_heads=%d dm_dim=%d'
          % (arch, n, n / GDN * 100, dm, dm / n * 100, ffn, ffn / n * 100, a.dm_heads, a.dm_dim), flush=True)
    del m

    m = build(arch).train().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    g = torch.Generator().manual_seed(11)
    torch.cuda.reset_peak_memory_stats()
    for i in range(4):
        x, y = batch(32, g)
        opt.zero_grad()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = m.forward_loss(x, y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e9
    t0 = time.time()
    for i in range(6):
        x, y = batch(32, g)
        opt.zero_grad()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = m.forward_loss(x, y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 6 * 1e3
    a = m.decoder_layers[0].self_attention_linear
    if arch == 'v53dms8':
        o_k, n_k = head_rows(a.dm_k.weight.grad, 8, 4)
        o_v, n_v = head_rows(a.dm_v.weight.grad, 8, 4)
        o_a, n_a = head_rows(a.dm_a_proj.weight.grad, 8, 4)
        print('   grads (layer 0): dm_k old-heads %.3e new-heads %.3e | dm_v %.3e / %.3e | dm_a_proj %.3e / %.3e | dm_A_log %s'
              % (o_k, n_k, o_v, n_v, o_a, n_a, ' '.join('%.1e' % v for v in a.dm_A_log.grad.tolist())), flush=True)
    print('   bs32 x 384: peak allocated %.2f GB | %.0f ms/step | last loss %.3f' % (peak, ms, loss.item()), flush=True)

    # 解码路径（随机初始化权重，只验证代码路径与状态结构）
    m.eval()
    ids = val[1000:1000 + 257].view(1, -1).cuda()
    AC = torch.autocast('cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        with AC:
            full, _ = m(ids[:, :-1])
        with AC:
            _, st = m(ids[:, :128])
        inc = []
        for t in range(128, 256):
            with AC:
                lg, st = m(ids[:, t:t + 1], state=st, pos_offset=t)
            inc.append(lg[0, 0].float())
        inc = torch.stack(inc, 0)
        A, B = full.float()[0][128:], inc
        tensors = []

        def rec(x):
            if torch.is_tensor(x):
                tensors.append(x)
            elif isinstance(x, (tuple, list)):
                for y in x:
                    rec(y)
        rec(st)
        nbytes = sum(t.numel() * t.element_size() for t in tensors)
        side = [tuple(t.shape) for t in tensors if t.dim() == 3 and t.shape[-1] == a.dm_dim and t.shape[-2] == a.dm_dim]
    print('   decode: argmax agree %.2f%% | |Δ| mean %.2e | state tensors %d, %.2f MB | side-memory state shapes (layer 0) %s'
          % ((A.argmax(-1) == B.argmax(-1)).float().mean().item() * 100, (A - B).abs().mean().item(), len(tensors), nbytes / 1e6,
             side[:1]), flush=True)
    del m, opt
    torch.cuda.empty_cache()
print('DMS8 SMOKE DONE')
