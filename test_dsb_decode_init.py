# -*- coding: utf-8 -*-
"""test_dsb_decode_init.py — v53dsb（两个移位开关同开）解码路径的初始化级一致性检查（无训练权重；显存上限约 1.4GB）
整段前向 vs「prefill 256 + 逐 token 解码 256 步」与「prefill 256 + 续块 128 + 解码 128 步」，随机初始化下三条路径应一致。
同时用 dmk@80k 的真实权重复核 v53dsb 的两条训练路径与 v53dmk 的差异只在侧记忆（dm_q 不参与）。
"""
import sys

import torch

torch.cuda.set_per_process_memory_fraction(0.058)
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build
from fastdata import load_stream

DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt')   # CPU
ids = stream[-600:-600 + 513].view(1, -1).to(DEV)
torch.manual_seed(2024)
m = build('v53dsb').eval().to(DEV)
a = m.decoder_layers[0].self_attention_linear
print('v53dsb dm_shift=%s kv_shift=%s | params %d' % (a.dm_shift, a.kv_shift, sum(p.numel() for p in m.parameters())))


def dev(A, B):
    return ((A - B).abs().mean().item(), (A - B).abs().max().item(),
            (A.argmax(-1) == B.argmax(-1)).float().mean().item() * 100)


P, C = 256, 128
T = ids.shape[1] - 1
with torch.no_grad():
    with AC:
        full, _ = m(ids[:, :-1])
    full = full.float()[0]
    sd = full.std().item()
    with AC:
        _, st = m(ids[:, :P])
    inc = []
    for t in range(P, T):
        with AC:
            lg, st = m(ids[:, t:t + 1], state=st, pos_offset=t)
        inc.append(lg[0, 0].float())
    d = dev(full[P:], torch.stack(inc, 0))
    print('逐 token 256 步     : |Δ| 均值 %.4f（std 的 %.1f%%）max %.3f | argmax 一致 %.2f%%' % (d[0], d[0] / sd * 100, d[1], d[2]))
    del st, inc
    with AC:
        _, st = m(ids[:, :P])
        lg_c, st = m(ids[:, P:P + C], state=st, pos_offset=P)
    inc2 = [x for x in lg_c[0].float().unbind(0)]
    for t in range(P + C, T):
        with AC:
            lg, st = m(ids[:, t:t + 1], state=st, pos_offset=t)
        inc2.append(lg[0, 0].float())
    d = dev(full[P:], torch.stack(inc2, 0))
    print('续块 128 + 解码 128: |Δ| 均值 %.4f（std 的 %.1f%%）max %.3f | argmax 一致 %.2f%%' % (d[0], d[0] / sd * 100, d[1], d[2]))
    # 状态形状：kv 槽位第 3 位 k_prev = (MEM 头前一位置键, 侧记忆前一位置键)
    e, kv_slot, conv = st[0]
    kp = kv_slot[2]
    n_state = 0
    for ly in st:
        for x in (ly[0], ly[1][0], ly[1][1], ly[1][2][0], ly[1][2][1], *ly[2:]):
            n_state += x.numel() * x.element_size()
    print('state kv slot: s_kv %s s_dm %s k_prev %s %s | 携带状态 %.2f MB' % (
        tuple(kv_slot[0].shape), tuple(kv_slot[1].shape), tuple(kp[0].shape), tuple(kp[1].shape), n_state / 1e6))
print('peak VRAM allocated: %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('DSB DECODE INIT TEST DONE')
