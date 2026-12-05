# -*- coding: utf-8 -*-
"""log_matmuls.py — 一步训练里每次矩阵乘类调用的（算子、形状、精度、调用位置）统计（小批量；显存约 2 GB）
   用 TorchFunctionMode 在 Python 层拦截 mm / bmm / addmm / matmul / einsum / F.linear / conv；autograd 反向里 C++ 发出的
   同类调用拦不到，但它们的形状就是前向调用的转置，按前向调用 + 对应的反向 kernel 数即可对上。
   用法：python log_matmuls.py [batch] [arch]      默认 2 / v53dmp
"""
import collections
import sys
import traceback

import torch
from torch.overrides import TorchFunctionMode

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2
ARCH = sys.argv[2] if len(sys.argv) > 2 else 'v53dmp'
WATCH = {}
for n in ('mm', 'bmm', 'addmm', 'matmul', 'einsum', 'linear', 'conv1d', 'baddbmm', 'mul'):
    WATCH[n] = getattr(torch, n, None) if n != 'linear' else torch.nn.functional.linear
WATCH = {v: k for k, v in WATCH.items() if v is not None}
rec = collections.Counter()
phase = ['fwd']


def desc(t):
    if isinstance(t, torch.Tensor):
        return 'x'.join(str(s) for s in t.shape) + ':' + str(t.dtype).replace('torch.', '').replace('bfloat16', 'bf16').replace('float32', 'f32').replace('float64', 'f64') + ('' if t.stride(-1) == 1 else '†')
    return type(t).__name__


def where():
    for fr in reversed(traceback.extract_stack()[:-1]):
        f = fr.filename.replace('\\', '/')
        if '/torch/' in f or f.endswith('log_matmuls.py'):
            continue
        return f.split('/')[-1] + ':%d' % fr.lineno
    return '?'


class Log(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        n = WATCH.get(func)
        if n is not None and (n != 'mul' or any(isinstance(a, torch.Tensor) and a.dim() >= 2 for a in args)):
            a = list(args)
            if n in ('addmm', 'linear'):
                a = [a[1] if n == 'addmm' else a[0], a[2] if n == 'addmm' else a[1]] + ([] if n == 'addmm' else list(args[2:]))
            rec[(phase[0], n, ','.join(desc(t) for t in a if isinstance(t, torch.Tensor)), where())] += 1
        return func(*args, **(kwargs or {}))


torch.manual_seed(2024)
from train_ab import build   # noqa: E402 （导入 dmuon 约 1 分钟）
m = build(ARCH).to('cuda')
S = 384
ids = torch.randint(1, 6000, (B, S + 1), device='cuda')
AC = torch.autocast('cuda', dtype=torch.bfloat16)
with Log():
    for _ in range(2):                       # 第 1 遍预热 autocast 缓存 / cuBLAS 句柄；只统计第 2 遍
        rec.clear()
        phase[0] = 'fwd'
        with AC:
            loss, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
        phase[0] = 'bwd'
        loss.backward()
        torch.cuda.synchronize()
tot = collections.Counter()
print('arch %s | batch %d x %d | autocast bf16' % (ARCH, B, S))
print('%-4s %-7s %5s  %-58s %s' % ('ph', 'op', 'n', 'shapes:dtype', 'caller'))
for (ph, n, sh, w), c in sorted(rec.items(), key=lambda kv: (kv[0][0], -kv[1], kv[0][1])):
    print('%-4s %-7s %5d  %-58s %s' % (ph, n, c, sh[:58], w))
    tot[(ph, n, sh)] += c
print('total intercepted calls: fwd %d | bwd %d' % (sum(c for (p, _, _, _), c in rec.items() if p == 'fwd'),
                                                   sum(c for (p, _, _, _), c in rec.items() if p == 'bwd')))
print('LOG MATMULS DONE')
