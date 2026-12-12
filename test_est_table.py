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
from est_table import slot_table, slot_table_naive   # noqa: E402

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
print('EST TABLE TEST %s (device %s)' % ('PASS' if ok else 'FAIL', DEV))
sys.exit(0 if ok else 1)
