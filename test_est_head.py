# -*- coding: utf-8 -*-
"""test_est_head.py — EST 头接进模型之后的功能检查（arch v53dye = v53dy + est_head=4096；在 dy@80k 的六开关数值路径下跑，
    环境变量由 run_test_est_head.sh 设置；GPU 空闲时约 2 分钟）。
  1) 参数量 105,862,877（dy 105,494,237 + 5 × 96 × 768；GDN 106,293,052）；每层 est_head == 4096，est_W 全零
  2) 第 0 步逐位相同：同种子下 v53dye 与 v53dy 在真实文本上的 logits 逐位相等（est_W 零初始化 = 恰好加 0）
  3) 状态结构：kv 槽有 4 个元素，第 4 个是（表 E (B, 4096, 96)、窗口前最后两个 token id）
  4) 模型里的 EST 语义：构造「段落 A + 间隔 + 段落 A 重复」，层 0 的 EST 读出在重复段每个位置 = 上一次那个位置后面跟的 token 的身份码
  5) EST 确实进了前向：把 est_W 设成小的随机数后 logits 与 dy 不同；表里非零槽位数 ≤ 窗口内不同的写地址数
  6) 解码一致性（est_W 非零）：prefill 128 + 逐 token 128 步 对 整段前向
  7) 因果性（est_W 非零）：改动后面的 token 不影响前面位置的 logits
  8) 一步训练（est_W 从零开始）：loss 有限；est_W 的梯度非零且有限
输出 test_est_head.out。"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import est_table                                                   # noqa: E402

torch.manual_seed(2024)
GDN_PARAMS, DY_PARAMS = 106_293_052, 105_494_237
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
ok = True
m = build('v53dye').cuda()
torch.manual_seed(2024)
m0 = build('v53dy').cuda()
n = sum(p.numel() for p in m.parameters())
ats = [l_.self_attention_linear for l_ in m.decoder_layers]
c1 = (n == 105862877 and n <= GDN_PARAMS and all(a.est_head == 4096 for a in ats)
      and all(torch.count_nonzero(a.est_W) == 0 for a in ats) and tuple(ats[0].est_W.shape) == (96, 768))
ok &= c1
print('1) v53dye：参数 %s（dy %s；GDN %s）| 每层 est_head %s | est_W 形状 %s 且全零 %s → %s' % (
    f'{n:,}', f'{DY_PARAMS:,}', f'{GDN_PARAMS:,}', sorted({a.est_head for a in ats}), tuple(ats[0].est_W.shape),
    all(torch.count_nonzero(a.est_W) == 0 for a in ats), 'PASS' if c1 else 'FAIL'))

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 385] for i in range(0, 4 * 3000, 3000)]).cuda()
m.eval()
m0.eval()


@torch.no_grad()
def logits(model, x, st=None, pos=0):
    with AC:
        return model(x, st, pos)


with torch.no_grad():
    la, _ = logits(m, ids[:, :-1])
    lb, _ = logits(m0, ids[:, :-1])
c2 = torch.equal(la.float(), lb.float())
ok &= c2
print('2) 第 0 步逐位相同：v53dye 对 v53dy 的 logits 逐位相等 %s（|Δ| 最大 %.3e）→ %s' % (
    c2, (la.float() - lb.float()).abs().max().item(), 'PASS' if c2 else 'FAIL'))

with torch.no_grad():
    _, st = logits(m, ids[:, :-1])
kv = st[0][1]
est = kv[3] if len(kv) == 4 else None
c3 = (len(kv) == 4 and isinstance(est, tuple) and len(est) == 3 and tuple(est[0].shape) == (4, 4096, 96)
      and est[1].shape == (4,) and est[2].shape == (4,) and est[1].dtype == torch.long
      and all(len(st[i][1]) == 4 for i in range(len(st))))
ok &= c3
print('3) 状态结构：kv 槽 %d 个元素；EST 状态 =（表 %s，prev %s，prev %s）；每层都是 4 槽 %s → %s' % (
    len(kv), tuple(est[0].shape) if est else None, tuple(est[1].shape) if est else None, tuple(est[2].shape) if est else None,
    all(len(st[i][1]) == 4 for i in range(len(st))), 'PASS' if c3 else 'FAIL'))
print('   窗口末尾的两个 token（状态里）%s %s | 实际 %s %s' % (est[1].tolist(), est[2].tolist(), ids[:, -2].tolist(), ids[:, -3].tolist()))

# 4) EST semantics inside the model (layer 0): repeated passage
cap = []
_orig = est_table.slot_table


def spy(ids_, value_, E0_, p1_, p2_, A_):
    r_, E1_, pr_ = _orig(ids_, value_, E0_, p1_, p2_, A_)
    cap.append((ids_.detach().clone(), value_.detach().float().clone(), r_.detach().float().clone()))
    return r_, E1_, pr_


torch.manual_seed(1)
n_, gap = 12, 20
seq = torch.cat([torch.randint(0, 6000, (1, 30)), torch.randint(6000, 12000, (1, n_)), torch.randint(12000, 20000, (1, gap))], 1)
seq = torch.cat([seq, seq[:, 30:30 + n_]], 1).cuda()
est_table.slot_table = spy
try:
    with torch.no_grad():
        logits(m, seq[:, :-1])
finally:
    est_table.slot_table = _orig
s_ids, s_val, s_r = cap[0]
start = 30 + n_ + gap
# the exact contract, independent of hash collisions: the readout equals the reference loop on the same inputs
s_E0 = torch.zeros(s_ids.shape[0], 4096, s_val.shape[-1], dtype=torch.float64, device=s_ids.device)
r_ref, _ = est_table.slot_table_naive(s_ids.cpu(), s_val.double().cpu(), s_E0, torch.full((s_ids.shape[0],), -1), torch.full((s_ids.shape[0],), -1), 4096)
exact = torch.equal(s_r[0].double().cpu(), r_ref[0])
hits = sum(bool(torch.equal(s_r[0, start + k], s_val[0, 30 + k + 1])) for k in range(1, n_ - 1))
first_zero = torch.count_nonzero(s_r[0, start]) == 0
c4 = exact and first_zero and hits >= n_ - 4
ok &= c4
print('4) 模型里的 EST 语义（层 0；重复段 %d 个 token，间隔 %d）：读出与参考循环逐项相等 %s | 重复段首位置查无此条 %s | '
      '重复段第 1..%d 个位置里读出「上一次的后继身份码」的 %d 个（二元组哈希偶有碰撞，允许少数被覆盖）→ %s' % (
          n_, gap, exact, first_zero, n_ - 3, hits, 'PASS' if c4 else 'FAIL'))

# 5) the head is wired into the forward
with torch.no_grad():
    for a in ats:
        a.est_W.normal_(0.0, 0.02)
    lc, st2 = logits(m, ids[:, :-1])
E = st2[0][1][3][0]
nz = int((E.abs().sum(-1) > 0).sum().item())
c5 = not torch.equal(lc.float(), lb.float()) and 0 < nz <= 4 * 384
ok &= c5
print('5) est_W 非零后 logits 与 dy 不同 %s | 层 0 的表里非零槽位 %d 个（≤ 写入次数 %d）→ %s' % (
    not torch.equal(lc.float(), lb.float()), nz, 4 * 384, 'PASS' if c5 else 'FAIL'))


def report(tag, a, b, thr_rel, thr_arg):
    d_rel = (a - b).abs().mean().item() / b.std().item() * 100
    d_arg = (a.argmax(-1) == b.argmax(-1)).float().mean().item() * 100
    print('%s：|Δ| 均值 %.2e（std 的 %.2f%%）最大 %.2e | argmax 一致 %.2f%% → %s' % (
        tag, (a - b).abs().mean().item(), d_rel, (a - b).abs().max().item(), d_arg, 'PASS' if (d_rel < thr_rel and d_arg > thr_arg) else 'FAIL'))
    return d_rel < thr_rel and d_arg > thr_arg


P, T = 128, 128
with torch.no_grad():
    full, _ = logits(m, ids[:, :-1])
    _, sd = logits(m, ids[:, :P], None, 0)
    outs = []
    for t in range(T):
        lo, sd = logits(m, ids[:, P + t:P + t + 1], sd, P + t)
        outs.append(lo)
    ok &= report('6) 解码一致性（est_W 非零：prefill 128 + 逐 token 128 步，对整段）', full[:, P:P + T].float(), torch.cat(outs, 1).float(), 1.0, 97.0)
    ids2 = ids.clone()
    ids2[0, 300:] = (ids2[0, 300:] + 7) % 20000 + 1
    lb2, _ = logits(m, ids2[:, :-1])
c7 = torch.equal(lc[0, :299].float(), lb2[0, :299].float()) and not torch.equal(lc[0, 300:].float(), lb2[0, 300:].float())
ok &= c7
print('7) 因果性（est_W 非零）：改第 300 个及之后的 token，前面 299 个位置的 logits 逐位不变 %s → %s' % (c7, 'PASS' if c7 else 'FAIL'))

m.train()
torch.manual_seed(0)
with torch.no_grad():
    for a in ats:
        a.est_W.zero_()
x, y = ids[:, :256], ids[:, 1:257]
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt.zero_grad(set_to_none=True)
with AC:
    loss, _ = m.forward_loss(x, y, fused_ce=True)
loss.backward()
gn = sum(a.est_W.grad.float().pow(2).sum().item() for a in ats)
fin = all(a.est_W.grad is not None and torch.isfinite(a.est_W.grad).all() for a in ats)
bad = [n_ for n_, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
c8 = bool(torch.isfinite(loss)) and fin and gn > 0 and not bad
ok &= c8
print('8) 一步训练（est_W 从零开始）：loss %.4f | est_W 的梯度平方和 %.3e（应 > 0）| est_W 梯度全部有限 %s | 非有限梯度 %d 个 → %s' % (
    loss.item(), gn, fin, len(bad), 'PASS' if c8 else 'FAIL'))
print('EST HEAD TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
