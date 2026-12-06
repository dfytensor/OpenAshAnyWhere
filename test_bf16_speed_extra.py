# -*- coding: utf-8 -*-
"""test_bf16_speed_extra.py — test_bf16_speed.py 的三项补充（GPU 空闲时约 2 分钟；配置代号与该脚本相同）：
   1. 交叉熵反向里形状含词表维的矩阵乘：kernel 名与耗时（allow_tf32=True，与训练一致；D 对 F）
      —— test_bf16_speed.py 第 4 节漏了 record_shapes，报了 0.0 ms，这里补上
   2. 梯度偏差最大的几个张量：相对偏差与绝对量级（|g|、|Δg|）一起看
   3. 续块携带状态的类型结构：D 与 E 逐层对照（v5.5-FB 不应改变任何状态的类型）
"""
import sys

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._fused.TRITON_OK and O._fpack.TRITON_OK and not O._CE_BF16_BWD
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
batch = torch.stack([stream[s:s + 769] for s in range(1000, 1000 + 32 * 1000, 1000)]).to(DEV)
del stream
X, Y = batch[:, :384], batch[:, 1:385]
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CFG = {
    'A default': (False, False, False, False, False),
    'D chain': (True, True, True, False, False),
    'E D+fla-bf16': (True, True, True, True, False),
    'F E+ce-gemm': (True, True, True, True, True),
}


def set_cfg(name):
    O._CE_BF16_BWD, O._TRITON_FUSE, O._FUSE_FLAPACK, O._FLA_BF16_IN, O._CE_BF16_GEMM = CFG[name]


def grads(name):
    set_cfg(name)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.cuda.synchronize()
    return {n: p.grad.detach().clone() for n, p in named if p.grad is not None}


G = {k: grads(k) for k in CFG}
torch.cuda.empty_cache()

print('=== 1. 交叉熵反向里形状含词表维的矩阵乘（只剖析反向；allow_tf32=True）===')
GEMM_OPS = ('aten::mm', 'aten::addmm', 'aten::bmm')
for k in ('D chain', 'F E+ce-gemm'):
    set_cfg(k)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        loss.backward()
        torch.cuda.synchronize()
    agg = {}
    for ev in prof.events():
        if ev.name not in GEMM_OPS:
            continue
        flat = [d for s_ in (ev.input_shapes or []) if isinstance(s_, (list, tuple)) for d in s_]
        if 23004 in flat:
            ks = getattr(ev, 'kernels', None) or []
            kn = str(ks[0][0]) if ks else '?'
            a = agg.setdefault(kn[:64], [0, 0.0])
            a[0] += 1
            a[1] += sum(float(kk[-1]) for kk in ks if len(kk) >= 3) / 1e3
    print('   %s：合计 %.1f ms' % (k, sum(v[1] for v in agg.values())))
    for kn, (cnt, ms) in sorted(agg.items(), key=lambda x: -x[1][1]):
        print('      %6.2f ms  %2d 次  %s' % (ms, cnt, kn))
    for _, p in named:
        p.grad = None
    torch.cuda.empty_cache()

print()
print('=== 2. 梯度偏差：相对与绝对（每对列相对偏差最大的 5 个，附 |g| 与 |Δg| 的 L2 范数）===')
for a, b in (('A default', 'D chain'), ('D chain', 'E D+fla-bf16'), ('E D+fla-bf16', 'F E+ce-gemm')):
    rows = sorted((((G[b][n].float() - G[a][n].float()).norm().item(), G[a][n].float().norm().item(), n) for n in G[a]),
                  key=lambda r: -(r[0] / max(r[1], 1e-30)))
    print('   %s -> %s' % (a, b))
    for dn, gn, n in rows[:5]:
        print('      相对 %7.2e | |g| %.3e | |Δg| %.3e | %s' % (dn / max(gn, 1e-30), gn, dn, n))
    big = [r for r in rows if r[1] > 1e-2]
    rel_big = sorted(r[0] / r[1] for r in big)
    print('      |g| > 1e-2 的 %d 个张量：相对偏差中位数 %.2e，最大 %.2e' % (
        len(big), rel_big[len(rel_big) // 2], rel_big[-1]))
del G
torch.cuda.empty_cache()

print()
print('=== 3. 续块携带状态的类型结构（两段 384，第二段返回的状态）===')


def shape_of(st):
    if isinstance(st, torch.Tensor):
        return str(st.dtype).replace('torch.', '') + str(tuple(st.shape))
    if isinstance(st, (tuple, list)):
        return '(' + ', '.join(shape_of(s) for s in st) + ')'
    return repr(st)


sig = {}
for k in ('D chain', 'E D+fla-bf16'):
    set_cfg(k)
    with torch.no_grad(), AC:
        _, st = m._hidden(X, None, 0)
        _, st2 = m._hidden(batch[:, 384:768], st, 384)
        torch.cuda.synchronize()
        sig[k] = [shape_of(s) for s in st2]
print('   逐层类型与形状（D 与 E 相同：%s）' % (sig['D chain'] == sig['E D+fla-bf16']))
print('   第 1 层：' + sig['D chain'][0])
dt = sorted(set(t for t in sig['E D+fla-bf16'][0].replace('(', ' ').replace(')', ' ').replace(',', ' ').split()
               if t.startswith(('float', 'bfloat'))))
print('   其中的类型：%s（bf16 来自模型原有的状态分量，D 配置下相同）' % dt)
print('BF16 SPEED EXTRA DONE')
