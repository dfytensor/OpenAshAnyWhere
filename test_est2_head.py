# -*- coding: utf-8 -*-
"""test_est2_head.py — v53dye2（dy + 带精确标签校验的双头 EST：2-gram + 3-gram，各 16384 槽位）的模型内功能测试（GPU，约 20 秒）。
  1) 构造与参数量：106,231,517（≤ GDN 106,293,052），每层 est_Ws 两个 (96, 768) 全零
  2) 第 0 步与 dy 逐位相同
  3) _id_code_h0 与层内 c_tok[:, :, :, 0] 逐位/浮点一致
  4) 状态结构与体积：len(state) == 6，EST 状态仅存 (tag int64, val int32, prev) 共 0.38 MB（B=1）
  5) est_Ws 非零后 logits 与 dy 不同
  6) 解码一致性（est_Ws 非零：prefill 128 + 逐 token 128 步 对 整段）
  7) 因果性（est_Ws 非零：改位置 300 之后，前 299 个位置 logits 逐位不变）
  8) 一步训练（est_Ws 从零开始）：全部 10 个 est_Ws 梯度非零且有限，loss 有限
"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402

GDN_PARAMS = 106_293_052
torch.manual_seed(2024)
m = build('v53dye2').cuda()
torch.manual_seed(2024)
md = build('v53dy').cuda()
n, nd = sum(p.numel() for p in m.parameters()), sum(p.numel() for p in md.parameters())
ats = [l_.self_attention_linear for l_ in m.decoder_layers]
ok = True

# 1) params & zero init
ws_ok = all(len(a.est_Ws) == 2 and all(w.shape == (96, 768) and float(w.abs().max().item()) == 0.0 for w in a.est_Ws) for a in ats)
c1 = (n == 106_231_517 and n <= GDN_PARAMS and n == nd + 5 * 2 * 96 * 768 and ws_ok)
ok &= c1
print('1) v53dye2：参数 %s（dy %s；GDN %s）| 10 个 est_Ws 全零且形状 (96, 768) %s → %s' % (
    f'{n:,}', f'{nd:,}', f'{GDN_PARAMS:,}', ws_ok, 'PASS' if c1 else 'FAIL'))

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 384] for i in range(1000, 1000 + 4 * 503, 503)]).cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)

# 2) step 0 bitwise equal to dy
m.eval()
md.eval()
with torch.no_grad(), AC:
    lg_e, st_e = m(ids)
    lg_d, _ = md(ids)
c2 = torch.equal(lg_e, lg_d)
ok &= c2
print('2) 第 0 步逐位相同：v53dye2 对 v53dy 的 logits 逐位相等 %s（|Δ| 最大 %.3e）→ %s' % (
    c2, (lg_e.float() - lg_d.float()).abs().max().item(), 'PASS' if c2 else 'FAIL'))

# 3) _id_code_h0 matches layer c_tok[:, :, :, 0]
with torch.no_grad():
    a0 = ats[0]
    c_raw = a0.state_em(ids[:1, :32])
    if a0.state_proj is not None:
        c_raw = a0.state_proj(c_raw)
    c_ref = (c_raw.view(1, 32, a0.d_head, a0.heads)[..., 0] * a0.em_scale).float()
    c_got = a0._id_code_h0(ids[:1, :32])
    diff3 = (c_ref - c_got).abs().max().item()
c3 = diff3 < 1e-6
ok &= c3
print('3) _id_code_h0 与 c_tok[:, :, :, 0] 一致：|Δ|max = %.2e → %s' % (diff3, 'PASS' if c3 else 'FAIL'))

# 4) state structure & size
est_sts = st_e[-1]
bytes_per_b = sum((K.numel() * K.element_size() + V.numel() * V.element_size() + p.numel() * p.element_size()) // ids.shape[0]
                  for (K, V, p) in est_sts)
c4 = (len(st_e) == 6 and len(est_sts) == 2 and est_sts[0][0].shape == (4, 16384) and est_sts[1][0].shape == (4, 16384)
      and bytes_per_b < 500_000)
ok &= c4
print('4) 状态结构：len(state)=%d | EST 状态 2 张 16384 表 | 每样本 EST 状态 %.1f KB → %s' % (
    len(st_e), bytes_per_b / 1024, 'PASS' if c4 else 'FAIL'))

# 5) non-zero est_Ws changes logits
with torch.no_grad():
    torch.manual_seed(7)
    for a in ats:
        for w in a.est_Ws:
            w.normal_(0.0, 0.05)
with torch.no_grad(), AC:
    lg_nz, _ = m(ids)
c5 = not torch.equal(lg_nz, lg_d)
ok &= c5
print('5) est_Ws 非零后 logits 与 dy 不同 %s（|Δ|均值 %.3e）→ %s' % (
    c5, (lg_nz.float() - lg_d.float()).abs().mean().item(), 'PASS' if c5 else 'FAIL'))

# 6) decode consistency (non-zero est_Ws)
P_, T_ = 128, 128
with torch.no_grad(), AC:
    full, _ = m(ids[:, :P_ + T_])
    _, st = m(ids[:, :P_], None, 0)
    outs = []
    for t in range(T_):
        lo, st = m(ids[:, P_ + t:P_ + t + 1], st, P_ + t)
        outs.append(lo)
cat = torch.cat(outs, 1).float()
ref = full[:, P_:P_ + T_].float()
d_rel = (cat - ref).abs().mean().item() / ref.std().item() * 100
d_arg = (cat.argmax(-1) == ref.argmax(-1)).float().mean().item() * 100
c6 = d_rel < 1.0 and d_arg > 97.0
ok &= c6
print('6) 解码一致性（est_Ws 非零：prefill 128 + 逐 token 128 步，对整段）：|Δ| 均值 %.2e（std 的 %.2f%%）| argmax 一致 %.2f%% → %s' % (
    (cat - ref).abs().mean().item(), d_rel, d_arg, 'PASS' if c6 else 'FAIL'))

# 7) causality (non-zero est_Ws)
ids2 = ids.clone()
ids2[:, 300:] = torch.randint(1, 23000, (4, 84), device='cuda')
with torch.no_grad(), AC:
    lg_a, _ = m(ids)
    lg_b, _ = m(ids2)
c7 = torch.equal(lg_a[:, :300], lg_b[:, :300])
ok &= c7
print('7) 因果性（est_Ws 非零）：改第 300 个及之后 token，前 300 位 logits 逐位不变 %s → %s' % (c7, 'PASS' if c7 else 'FAIL'))

# 8) one training step from zero est_Ws
m.train()
with torch.no_grad():
    for a in ats:
        for w in a.est_Ws:
            w.zero_()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt.zero_grad(set_to_none=True)
with AC:
    loss, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
loss.backward()
ws_g = [w.grad for a in ats for w in a.est_Ws]
n_nz = sum(1 for g in ws_g if g is not None and g.float().norm().item() > 0)
all_fin = all(g is not None and torch.isfinite(g).all().item() for g in ws_g)
bad_other = sum(1 for p in m.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
c8 = math.isfinite(loss.item()) and n_nz == 10 and all_fin and bad_other == 0
ok &= c8
print('8) 一步训练（est_Ws 从零开始）：loss %.4f | est_Ws 梯度非零 %d/10 | 全部有限 %s | 非有限梯度 %d 个 → %s' % (
    loss.item(), n_nz, all_fin, bad_other, 'PASS' if c8 else 'FAIL'))
print('EST2 HEAD TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
