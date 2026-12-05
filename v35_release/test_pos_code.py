# -*- coding: utf-8 -*-
"""test_pos_code.py — v5.3DMP 位置码本查表的确定性反向：正确性验证（CPU 即可；GPU 上另测确定性）
   被测类 _PosCodeLookup 在 open_ash_v3.py 里（前向 = F.embedding；反向 = float64 one-hot 矩阵乘）。
   1. 前向输出与 F.embedding 逐位相同（含 stride-0 的展开索引与钳位索引）
   2. 梯度与 autograd 对 F.embedding 的梯度一致：float64 权重下精确相等；float32 下在舍入误差内
   3. 整条"查表 → 线性 → 加到 c"的链上，替换前后的前向逐位相同
用法：python test_pos_code.py            （Windows 原生栈 / CPU）
      python test_pos_code.py --cuda     （同一进程内重复反向 20 次，梯度逐位相同）
"""
import importlib
import os
import sys

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
_mod = os.environ.get('POS_CODE_MODULE', 'open_ash_v3')
if _mod != 'open_ash_v3':
    sys.path.insert(0, os.environ['POS_CODE_PATH'])
else:
    sys.path.insert(0, r'F:\OpenASH2605')
O = importlib.import_module(_mod)

dev = 'cuda' if '--cuda' in sys.argv and torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
ok = True

for dtype in (torch.float64, torch.float32):
    P, r, B, S = 384, 64, 32, 384
    w0 = torch.randn(P, r, dtype=dtype, device=dev) * 0.02
    idx = torch.arange(0, S, device=dev).clamp(max=P - 1).expand(B, S)          # 与训练时完全相同的索引（含 stride 0）
    # 1. 前向逐位
    a = O._PosCodeLookup.apply(w0, idx)
    b = F.embedding(idx, w0)
    same = torch.equal(a, b)
    ok &= same
    print('[%s] forward bitwise equal to F.embedding: %s' % (dtype, same))
    # 2. 梯度对 autograd 的参考
    w1 = w0.clone().requires_grad_(True)
    w2 = w0.clone().requires_grad_(True)
    g = torch.randn(B, S, r, dtype=dtype, device=dev)
    (O._PosCodeLookup.apply(w1, idx) * g).sum().backward()
    (F.embedding(idx, w2) * g).sum().backward()
    d = (w1.grad - w2.grad).abs().max().item()
    rel = d / w2.grad.abs().max().item()
    if dtype == torch.float64:
        # CPU 上矩阵乘与参考的累加都精确 → 要求逐位相同；CUDA 上两者的累加顺序不同，只要求到双精度的舍入误差
        good = (d == 0.0) if dev == 'cpu' else (d < 1e-12)
        print('[%s] grad vs autograd reference: max|Δ| = %.3e -> %s' % (dtype, d, 'EXACT' if d == 0.0 else ('OK (double-precision rounding)' if good else 'DIFFERS')))
    else:
        good = rel < 1e-6
        print('[%s] grad vs autograd reference: max|Δ| = %.3e (relative %.1e) -> %s' % (dtype, d, rel, 'OK' if good else 'MISMATCH'))
    ok &= good

# 3. 链路：查表 → Linear → 缩放，替换前后前向逐位相同（autocast bf16 下）
P, r, D = 384, 64, 768
torch.manual_seed(1)
E = torch.nn.Embedding(P, r).to(dev)
L = torch.nn.Linear(r, D, bias=False).to(dev)
idx = torch.arange(0, 384, device=dev).clamp(max=P - 1).expand(32, 384)
ac = torch.autocast('cuda', dtype=torch.bfloat16) if dev == 'cuda' else torch.autocast('cpu', dtype=torch.bfloat16)
with torch.no_grad():
    with ac:
        old = L(E(idx)) * 1.0
        new = L(O._PosCodeLookup.apply(E.weight, idx)) * 1.0
same = torch.equal(old, new)
ok &= same
print('[chain, autocast bf16] old path vs new path forward bitwise equal: %s' % same)

# 4. 确定性：同一输入重复 20 次反向，梯度逐位相同
grads = []
for _ in range(20):
    w = torch.randn(P, r, device=dev).mul(0.02).requires_grad_(True)
    (O._PosCodeLookup.apply(w, idx) * torch.ones(32, 384, r, device=dev)).sum().backward()
    grads.append(w.grad.clone())
det = all(torch.equal(grads[0], g_) for g_ in grads[1:])
ok &= det
print('[%s] determinism: 20 repeated backwards bitwise identical: %s' % (dev, det))
print('POS CODE TEST', 'PASS' if ok else 'FAIL')
