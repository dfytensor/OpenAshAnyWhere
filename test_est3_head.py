# -*- coding: utf-8 -*-
"""test_est3_head.py — v53dye3（dy + 输出端 EST-PTR 直通词表指针，2g+3g 各 16384 槽位）的模型内功能测试（GPU，约 25 秒）。
  1) 构造与参数量：105,519,135（GDN 99.27%）；fc2 全零；203 个共有权重与 v53dy 逐位相同
  2) 第 0 步与 dy 逐位相同（|Δ|max = 0）
  3) fc2 非零后单 token 最多改变 2 个词表 logit
  4) 解码一致性（fc2 非零：prefill 128 + 逐 token 128 步 对 整段，含 EST 状态与 streak 携带）
  5) 因果性（fc2 非零：改位置 300 之后，前 300 位 logits 逐位不变）
  6) 两步训练（从零 fc2 开始）：第 1 步 fc2 梯度非零有限；第 2 步 fc1 梯度非零有限；全程无非有限梯度
"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402

GDN_PARAMS = 106_293_052
torch.manual_seed(2024)
m = build('v53dye3').cuda()
torch.manual_seed(2024)
md = build('v53dy').cuda()
n, nd = sum(p.numel() for p in m.parameters()), sum(p.numel() for p in md.parameters())
sd_e, sd_d = m.state_dict(), md.state_dict()
shared_eq = all(torch.equal(sd_e[k], sd_d[k]) for k in sd_d)
z_ok = float(m.est_ptr.fc2.weight.abs().max().item()) == 0.0 and float(m.est_ptr.fc2.bias.abs().max().item()) == 0.0
ok = True

c1 = (n == 105_519_135 and n <= GDN_PARAMS and n == nd + 24_898 and shared_eq and z_ok)
ok &= c1
print('1) v53dye3：参数 %s（dy %s；GDN %s）| 共有权重逐位相同 %s | fc2 全零 %s → %s' % (
    f'{n:,}', f'{nd:,}', f'{GDN_PARAMS:,}', shared_eq, z_ok, 'PASS' if c1 else 'FAIL'))

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 4 * 503, 503)]).cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)

m.eval(); md.eval()
with torch.no_grad(), AC:
    lg_e, st_e = m(ids[:, :-1])
    lg_d, _ = md(ids[:, :-1])
c2 = torch.equal(lg_e, lg_d)
ok &= c2
print('2) 第 0 步逐位相同：v53dye3 对 v53dy logits 逐位相等 %s（|Δ|max %.3e）→ %s' % (
    c2, (lg_e.float() - lg_d.float()).abs().max().item(), 'PASS' if c2 else 'FAIL'))

with torch.no_grad():
    torch.manual_seed(7)
    m.est_ptr.fc2.weight.normal_(0.0, 0.2)
    m.est_ptr.fc2.bias.fill_(1.0)
with torch.no_grad(), AC:
    lg_nz, _ = m(ids[:, :-1])
diff_m = (lg_nz != lg_d)
max_c = int(diff_m.sum(-1).max().item())
tot_c = int(diff_m.sum().item())
c3 = tot_c > 0 and max_c <= 2
ok &= c3
print('3) fc2 非零后改动位置 %d 处 | 单 token 最多改 %d 个词表 logit（应 ≤ 2）→ %s' % (tot_c, max_c, 'PASS' if c3 else 'FAIL'))

P_, T_ = 128, 128
with torch.no_grad(), AC:
    full, _ = m(ids[:, :P_ + T_])
    _, st = m(ids[:, :P_], None, 0)
    outs = []
    for t in range(T_):
        lo, st = m(ids[:, P_ + t:P_ + t + 1], st, P_ + t)
        outs.append(lo)
cat, ref = torch.cat(outs, 1).float(), full[:, P_:P_ + T_].float()
d_rel = (cat - ref).abs().mean().item() / ref.std().item() * 100
d_arg = (cat.argmax(-1) == ref.argmax(-1)).float().mean().item() * 100
c4 = d_rel < 1.0 and d_arg > 97.0
ok &= c4
print('4) 解码一致性（fc2 非零，含 EST+streak 状态携带）：|Δ|均值 %.2e（std 的 %.2f%%）| argmax 一致 %.2f%% → %s' % (
    (cat - ref).abs().mean().item(), d_rel, d_arg, 'PASS' if c4 else 'FAIL'))

ids2 = ids[:, :-1].clone()
ids2[:, 300:] = torch.randint(1, 23000, (4, 84), device='cuda')
with torch.no_grad(), AC:
    lg_a, _ = m(ids[:, :-1])
    lg_b, _ = m(ids2)
c5 = torch.equal(lg_a[:, :300], lg_b[:, :300])
ok &= c5
print('5) 因果性（含 streak，fc2 非零）：改第 300 位之后，前 300 位 logits 逐位不变 %s → %s' % (c5, 'PASS' if c5 else 'FAIL'))

m.train()
m.est_ptr.init_ptr()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt.zero_grad(set_to_none=True)
with AC:
    loss1, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
loss1.backward()
fc2_nz1 = m.est_ptr.fc2.weight.grad is not None and m.est_ptr.fc2.weight.grad.float().norm().item() > 0
bad1 = sum(1 for p in m.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
opt.step()

opt.zero_grad(set_to_none=True)
with AC:
    loss2, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
loss2.backward()
fc1_nz2 = m.est_ptr.fc1.weight.grad is not None and m.est_ptr.fc1.weight.grad.float().norm().item() > 0
bad2 = sum(1 for p in m.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
opt.step()
c6 = math.isfinite(loss1.item()) and math.isfinite(loss2.item()) and fc2_nz1 and fc1_nz2 and bad1 == 0 and bad2 == 0
ok &= c6
print('6) 两步训练：loss %.4f → %.4f | 第 1 步 fc2 非零 %s | 第 2 步 fc1 非零 %s | 非有限 %d → %s' % (
    loss1.item(), loss2.item(), fc2_nz1, fc1_nz2, bad1 + bad2, 'PASS' if c6 else 'FAIL'))
print('EST3 HEAD TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
