# -*- coding: utf-8 -*-
"""smoke_dmp.py — v53dmp（状态位置码本）冒烟（GPU 空闲时约 1 分钟）
 1) 参数量 104,140,387（= dmk − 旧 pos_em 1,572,864 + 7 层 × 73,729）；输入端 pos_em 已移除
 2) 位置钳位：同一个 token 在 pos_offset = 500 / 2047 下的输出与 383 逐位相同（索引钳到 383）
 3) 位置敏感性：pos_offset = 100 与 383 的输出不同（位置码确实进入了计算）
 4) 解码一致性：整段前向 vs prefill + 逐 token 解码 vs 续块 + 解码（验证 pos_offset 在增量路径上传递正确）
 5) 一步训练：loss 与梯度有限，新参数（state_pos_em / state_pos_proj / pos_scale）拿到非零梯度
"""
import sys

import torch

torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]) if len(sys.argv) > 1 else 0.5)
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream
from train_ab import build

DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt')   # CPU
ids = stream[-600:-600 + 513].view(1, -1)
torch.manual_seed(2024)
m = build('v53dmp').eval().to(DEV)
n = sum(p.numel() for p in m.parameters())
a = m.decoder_layers[0].self_attention_linear
print('v53dmp params %d (expect 104140387) | input pos_em is None: %s | state_pos=%s rows=%d | dm_shift=%s kv_shift=%s'
      % (n, m.pos_em is None, a.state_pos, a.pos_rows, a.dm_shift, a.kv_shift))
assert n == 104140387 and m.pos_em is None and a.state_pos and a.pos_rows == 384

tok = ids[:, :1].to(DEV)


@torch.no_grad()
def one(pos):
    with AC:
        lg, _ = m(tok, pos_offset=pos)
    return lg.float()


o383, o500, o2047, o100, o0 = one(383), one(500), one(2047), one(100), one(0)
print('2) clamp: |out(500) − out(383)| max = %g | |out(2047) − out(383)| max = %g（应均为 0）'
      % ((o500 - o383).abs().max().item(), (o2047 - o383).abs().max().item()))
print('3) sensitivity: |out(100) − out(383)| mean = %.5f | |out(0) − out(383)| mean = %.5f（应明显大于 0；logits std %.3f）'
      % ((o100 - o383).abs().mean().item(), (o0 - o383).abs().mean().item(), o383.std().item()))
assert (o500 - o383).abs().max().item() == 0.0 and (o2047 - o383).abs().max().item() == 0.0
assert (o100 - o383).abs().mean().item() > 0.0 and (o0 - o383).abs().mean().item() > 0.0

x = ids.to(DEV)
T = x.shape[1] - 1
with torch.no_grad():
    with AC:
        full, _ = m(x[:, :-1])
    full = full.float()[0]
    sd = full.std().item()

    def dev(A, B):
        return ((A - B).abs().mean().item(), (A.argmax(-1) == B.argmax(-1)).float().mean().item() * 100)

    P = 256
    with AC:
        _, st = m(x[:, :P])
    inc = []
    for t in range(P, T):
        with AC:
            lg, st = m(x[:, t:t + 1], state=st, pos_offset=t)
        inc.append(lg[0, 0].float())
    d1 = dev(full[P:], torch.stack(inc, 0))
    del st, inc
    with AC:
        _, st = m(x[:, :P])
        lg_c, st = m(x[:, P:P + 128], state=st, pos_offset=P)
    inc2 = [q for q in lg_c[0].float().unbind(0)]
    for t in range(P + 128, T):
        with AC:
            lg, st = m(x[:, t:t + 1], state=st, pos_offset=t)
        inc2.append(lg[0, 0].float())
    d2 = dev(full[P:], torch.stack(inc2, 0))
print('4) decode consistency at init: single-step |Δ| %.4f (std 的 %.1f%%) argmax %.2f%% | chunk+decode |Δ| %.4f (std 的 %.1f%%) argmax %.2f%%'
      % (d1[0], d1[0] / sd * 100, d1[1], d2[0], d2[0] / sd * 100, d2[1]))

# 4b) 加严：把位置码幅度放大 25 倍再测一遍——位置码主导输出时，增量路径上 pos_offset 若传错会明显暴露
with torch.no_grad():
    for ly in m.decoder_layers:
        ly.self_attention_linear.pos_scale.fill_(25.0)
    with AC:
        full, _ = m(x[:, :-1])
    full = full.float()[0]
    sd = full.std().item()
    with AC:
        _, st = m(x[:, :P])
    inc = []
    for t in range(P, T):
        with AC:
            lg, st = m(x[:, t:t + 1], state=st, pos_offset=t)
        inc.append(lg[0, 0].float())
    d3 = dev(full[P:], torch.stack(inc, 0))
    del st, inc
    with AC:
        _, st = m(x[:, :P])
        lg_c, st = m(x[:, P:P + 128], state=st, pos_offset=P)
    inc2 = [q for q in lg_c[0].float().unbind(0)]
    for t in range(P + 128, T):
        with AC:
            lg, st = m(x[:, t:t + 1], state=st, pos_offset=t)
        inc2.append(lg[0, 0].float())
    d4 = dev(full[P:], torch.stack(inc2, 0))
print('4b) with pos_scale x25 (position code dominates): single-step |Δ| %.4f (std 的 %.1f%%) argmax %.2f%% | chunk+decode |Δ| %.4f (std 的 %.1f%%) argmax %.2f%%'
      % (d3[0], d3[0] / sd * 100, d3[1], d4[0], d4[0] / sd * 100, d4[1]))

del m, st
torch.cuda.empty_cache()
torch.manual_seed(2024)
m = build('v53dmp').train().to(DEV)
w = torch.stack([stream[i:i + 385] for i in range(2000, 2000 + 4 * 450, 450)]).to(DEV)
with AC:
    loss, _ = m.forward_loss(w[:, :-1], w[:, 1:], fused_ce=True)
loss.backward()
gf = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
gn = {k: (p.grad.abs().sum().item() > 0) for k, p in m.named_parameters() if 'state_pos' in k or 'pos_scale' in k}
print('5) 1 train step @bs%d: loss %.4f | all grads finite: %s | new params with non-zero grad: %d / %d'
      % (w.shape[0], loss.item(), gf, sum(gn.values()), len(gn)))
assert gf and all(gn.values())
print('peak VRAM allocated: %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('DMP SMOKE DONE')
