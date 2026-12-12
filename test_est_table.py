# -*- coding: utf-8 -*-
"""test_est_table.py — 精确槽位转移表核心逻辑（est_table.py）的测试（CPU，float64，约 2 秒；GPU 空闲时再跑一遍 GPU 版）。
  1) 一次窗口：与逐位置循环的参考实现逐项相等（读出、窗口结束时的表）
  2) 跨窗口携带：把序列切成不等长的窗口依次算，拼起来的读出与整段一次算完逐项相等；结束时的表相等
  3) 逐 token 解码：每次只喂 1 个 token 并携带状态，与整段计算逐项相等
  4) 重复段语义：段落 A 重复出现后，重复段内每个位置的读出 = 上一次那个位置后面跟的 token 的值
  5) 梯度：对 value 与 E0 的自动微分与数值微分一致（相对误差 < 1e-6）
  6) 因果性：读出只依赖当前及之前的 token（改动后面的 token 不影响前面的读出）
环境变量 EST_DEVICE=cuda 时在 GPU 上跑。"""
import os
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from est_table import slot_table, slot_table_naive, slot_lookup_tagged, slot_lookup_tagged_naive, causal_match_streak   # noqa: E402

DEV = os.environ.get('EST_DEVICE', 'cpu')
torch.manual_seed(0)
ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print('%s %s%s' % ('PASS' if cond else 'FAIL', name, (' | ' + detail) if detail else ''))


def mk(B, T, D, V, dt=torch.float64):
    ids = torch.randint(0, V, (B, T), device=DEV)
    value = torch.randn(B, T, D, dtype=dt, device=DEV)
    return ids, value


# 1) one window vs the naive loop
B, T, D, A, V = 3, 40, 4, 16, 50
ids, value = mk(B, T, D, V)
E0 = torch.randn(B, A, D, dtype=torch.float64, device=DEV)
prev1, prev2 = torch.tensor([7, -1, 3], device=DEV), torch.tensor([9, -1, 5], device=DEV)
r, E1, _ = slot_table(ids, value, E0, prev1, prev2, A)
r_ref, E_ref = slot_table_naive(ids, value, E0, prev1, prev2, A)
check('1) 一次窗口对参考循环', torch.equal(r, r_ref) and torch.equal(E1, E_ref),
      '读出最大差 %.1e，表最大差 %.1e' % ((r - r_ref).abs().max().item(), (E1 - E_ref).abs().max().item()))

# 2) windowed carry
ids, value = mk(2, 95, D, V)
E = torch.zeros(2, A, D, dtype=torch.float64, device=DEV)
p1 = p2 = torch.tensor([-1, -1], device=DEV)
parts, bounds = [], [0, 30, 75, 95]
for s, e in zip(bounds[:-1], bounds[1:]):
    ri, E, (p1, p2) = slot_table(ids[:, s:e], value[:, s:e], E, p1, p2, A)
    parts.append(ri)
full_r, full_E, _ = slot_table(ids, value, torch.zeros_like(E), p1.new_tensor([-1, -1]), p1.new_tensor([-1, -1]), A)
check('2) 跨窗口携带（30 + 45 + 20）', torch.equal(torch.cat(parts, 1), full_r) and torch.equal(E, full_E),
      '读出最大差 %.1e，表最大差 %.1e' % ((torch.cat(parts, 1) - full_r).abs().max().item(), (E - full_E).abs().max().item()))

# 3) token-by-token decoding
E = torch.zeros(2, A, D, dtype=torch.float64, device=DEV)
p1 = p2 = torch.tensor([-1, -1], device=DEV)
outs = []
for t in range(ids.shape[1]):
    ri, E, (p1, p2) = slot_table(ids[:, t:t + 1], value[:, t:t + 1], E, p1, p2, A)
    outs.append(ri)
check('3) 逐 token 解码对整段', torch.equal(torch.cat(outs, 1), full_r) and torch.equal(E, full_E))

# 4) repeated passage: readout at repeat position k = value of the token after the earlier occurrence
V2, n, gap = 400, 12, 20
seq = torch.cat([torch.randint(0, 150, (1, 30)), torch.randint(150, 300, (1, n)), torch.randint(300, 400, (1, gap)),
                 torch.randint(150, 300, (1, 0))], 1)
A_pass = seq[:, 30:30 + n]
seq = torch.cat([seq, A_pass], 1).to(DEV)
val = torch.randn(1, seq.shape[1], 3, dtype=torch.float64, device=DEV)
r4, _, _ = slot_table(seq, val, torch.zeros(1, 4096, 3, dtype=torch.float64, device=DEV),
                      torch.tensor([-1], device=DEV), torch.tensor([-1], device=DEV), 4096)
start = 30 + n + gap
good = all(torch.equal(r4[0, start + k], val[0, 30 + k + 1]) for k in range(1, n - 1))
check('4) 重复段语义（间隔 20，A = 4096）', good, '重复段第 1..%d 个位置的读出 = 上一次的后继的值' % (n - 2))
r4c, _, _ = slot_table(seq, val, torch.zeros(1, 4, 3, dtype=torch.float64, device=DEV), torch.tensor([-1], device=DEV), torch.tensor([-1], device=DEV), 4)
check('4b) 槽位很少时（A = 4）读出不再逐项正确（碰撞确实会发生）', not all(torch.equal(r4c[0, start + k], val[0, 30 + k + 1]) for k in range(1, n - 1)))

# 5) gradients
ids, value = mk(2, 25, 3, V)
value = value.detach().requires_grad_(True)
E0 = torch.randn(2, A, 3, dtype=torch.float64, device=DEV).requires_grad_(True)
w = torch.randn(2, 25, 3, dtype=torch.float64, device=DEV)
loss = (slot_table(ids, value, E0, torch.tensor([3, -1], device=DEV), torch.tensor([4, -1], device=DEV), A)[0] * w).sum()
gv, gE = torch.autograd.grad(loss, (value, E0))
worst = 0.0
for _ in range(40):                                   # 40 个随机坐标上的数值微分
    t_ = (value if torch.rand(1).item() < 0.7 else E0)
    i = tuple(torch.randint(0, s_, (1,)).item() for s_ in t_.shape)
    eps = 1e-6
    old = t_[i].item()
    with torch.no_grad():
        t_[i] = old + eps
    lp = (slot_table(ids, value, E0, torch.tensor([3, -1], device=DEV), torch.tensor([4, -1], device=DEV), A)[0] * w).sum().item()
    with torch.no_grad():
        t_[i] = old - eps
    lm = (slot_table(ids, value, E0, torch.tensor([3, -1], device=DEV), torch.tensor([4, -1], device=DEV), A)[0] * w).sum().item()
    with torch.no_grad():
        t_[i] = old
    num = (lp - lm) / (2 * eps)
    ana = (gv if t_ is value else gE)[i].item()
    worst = max(worst, abs(num - ana) / max(1.0, abs(num)))
check('5) 梯度（40 个随机坐标的数值微分）', worst < 1e-6, '最差相对误差 %.1e' % worst)

# 6) causality
ids, value = mk(1, 30, 3, V)
ra, Ea, _ = slot_table(ids, value, torch.zeros(1, A, 3, dtype=torch.float64, device=DEV), torch.tensor([-1], device=DEV), torch.tensor([-1], device=DEV), A)
ids2 = ids.clone()
ids2[0, 20:] = torch.randint(0, V, (10,), device=DEV)
rb, _, _ = slot_table(ids2, value, torch.zeros(1, A, 3, dtype=torch.float64, device=DEV), torch.tensor([-1], device=DEV), torch.tensor([-1], device=DEV), A)
check('6) 因果性（改后面的 token 不影响前面的读出）', torch.equal(ra[:, :20], rb[:, :20]))

# 7) tagged lookup (2-gram & 3-gram): single window, non-empty init state, chunk carry, token-by-token, need_state=False, collision rejection, causality
for ng in (2, 3):
    ids_t = torch.randint(0, 60, (3, 45), device=DEV)
    h1, p1_, st1 = slot_lookup_tagged(ids_t, None, 16, ngram=ng, need_state=True)
    hr, pr_, str_ = slot_lookup_tagged_naive(ids_t, None, 16, ngram=ng)
    h1_ns, p1_ns, st1_ns = slot_lookup_tagged(ids_t, None, 16, ngram=ng, need_state=False)
    c_win = (torch.equal(h1, hr) and torch.equal(p1_, pr_) and all(torch.equal(a, b) for a, b in zip(st1, str_))
             and torch.equal(h1, h1_ns) and torch.equal(p1_, p1_ns) and st1_ns is None)
    check('7a-%dgram) 带标签一次窗口与参考循环 + need_state=False 逐位相等' % ng, c_win)

    # chunked carry (15 + 17 + 13) vs full
    st_c, hs, ps = None, [], []
    for s_, e_ in ((0, 15), (15, 32), (32, 45)):
        hi, pi, st_c = slot_lookup_tagged(ids_t[:, s_:e_], st_c, 16, ngram=ng)
        hs.append(hi)
        ps.append(pi)
    c_chk = torch.equal(torch.cat(hs, 1), h1) and torch.equal(torch.cat(ps, 1), p1_) and all(torch.equal(a, b) for a, b in zip(st_c, st1))
    check('7b-%dgram) 带标签跨窗口携带（15 + 17 + 13）逐位相等' % ng, c_chk)

    # token-by-token decode vs full
    st_d, hd, pd = None, [], []
    for t_ in range(ids_t.shape[1]):
        hi, pi, st_d = slot_lookup_tagged(ids_t[:, t_:t_ + 1], st_d, 16, ngram=ng)
        hd.append(hi)
        pd.append(pi)
    c_dec = torch.equal(torch.cat(hd, 1), h1) and torch.equal(torch.cat(pd, 1), p1_) and all(torch.equal(a, b) for a, b in zip(st_d, st1))
    check('7c-%dgram) 带标签逐 token 解码对整段逐位相等' % ng, c_dec)

    # collision rejection at tiny A=4 on fresh disjoint tokens: MUST never return a wrong token id from a colliding key!
    uniq = torch.arange(0, 60, device=DEV)[None]
    hu, pu, _ = slot_lookup_tagged(uniq, None, 4, ngram=ng)
    check('7d-%dgram) 极小槽位（A=4）全互异序列零碰撞误报' % ng, int(hu.sum().item()) == 0 and bool((pu == -1).all()))

    # repeated passage exact semantics with large A=16384
    seq_r = torch.cat([torch.arange(0, 30), torch.arange(100, 114), torch.arange(200, 225), torch.arange(100, 114)])[None].to(DEV)
    hrp, prp, _ = slot_lookup_tagged(seq_r, None, 16384, ngram=ng)
    st_pos = 30 + 14 + 25
    # k = ng-1 .. 12 should all hit exact next token seq_r[0, st_pos + k + 1]
    c_rep = all(bool(hrp[0, st_pos + k]) and int(prp[0, st_pos + k]) == int(seq_r[0, st_pos + k + 1]) for k in range(ng - 1, 13))
    c_miss0 = all(not bool(hrp[0, st_pos + k]) for k in range(0, ng - 1))
    check('7e-%dgram) 带标签重复段语义（k=%d..12 全中且准确，前 %d 位未命中）' % (ng, ng - 1, ng - 1), c_rep and c_miss0)

    # causality
    ids_c2 = ids_t.clone()
    ids_c2[:, 25:] = torch.randint(0, 60, (3, 20), device=DEV)
    hc2, pc2, _ = slot_lookup_tagged(ids_c2, None, 16, ngram=ng)
    check('7f-%dgram) 带标签因果性' % ng, torch.equal(h1[:, :25], hc2[:, :25]) and torch.equal(p1_[:, :25], pc2[:, :25]))

# 8) causal_match_streak: chunked carry, token-by-token decode, causality, repeated passage ramp-up
ids_s = torch.cat([torch.arange(0, 20), torch.arange(100, 115), torch.arange(200, 220), torch.arange(100, 115)])[None].to(DEV)
hs_f, ps_f, _ = slot_lookup_tagged(ids_s, None, 16384, ngram=3)
str_full, sst_full = causal_match_streak(ids_s, hs_f, ps_f)
# chunked
st_t, st_s, strs = None, None, []
for a_, b_ in ((0, 23), (23, 51), (51, ids_s.shape[1])):
    hi, pi, st_t = slot_lookup_tagged(ids_s[:, a_:b_], st_t, 16384, ngram=3)
    si, st_s = causal_match_streak(ids_s[:, a_:b_], hi, pi, st_s)
    strs.append(si)
c8a = torch.equal(torch.cat(strs, 1), str_full)
# token-by-token
st_t, st_s, strs = None, None, []
for t_ in range(ids_s.shape[1]):
    hi, pi, st_t = slot_lookup_tagged(ids_s[:, t_:t_ + 1], st_t, 16384, ngram=3)
    si, st_s = causal_match_streak(ids_s[:, t_:t_ + 1], hi, pi, st_s)
    strs.append(si)
c8b = torch.equal(torch.cat(strs, 1), str_full)
# causality + repeated passage ramp-up (at repeat pos + 7, streak == 1.0; before repeat, streak == 0.0)
ids_s2 = ids_s.clone()
ids_s2[:, 50:] = torch.randint(500, 600, (1, ids_s.shape[1] - 50), device=DEV)
hs_2, ps_2, _ = slot_lookup_tagged(ids_s2, None, 16384, ngram=3)
str_2, _ = causal_match_streak(ids_s2, hs_2, ps_2)
c8c = torch.equal(str_full[:, :50], str_2[:, :50]) and float(str_full[0, 55 + 7].item()) > 0.99 and float(str_full[0, 55].item()) == 0.0
check('8) causal_match_streak（跨窗携带 / 逐 token 解码 / 因果性 / 重复段拉满）', c8a and c8b and c8c,
      '重复段首位 %.2f → 第 8 位 %.2f' % (str_full[0, 55].item(), str_full[0, 55 + 7].item()))

print('EST TABLE TEST %s (device %s)' % ('PASS' if ok else 'FAIL', DEV))
sys.exit(0 if ok else 1)
