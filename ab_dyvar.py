# -*- coding: utf-8 -*-
"""ab_dyvar.py — dy 系新变体的发射前 A/B（全精度；通用版，变体由环境变量 DYV_ARCH 给出，基座固定为 v53dy = dy）。
    同一种子（2024）、每一步同一批数据、dy@80k 的数值路径（run_ab_dyvar.sh 设与链相同的环境变量）下，逐步比较 v53dy 与变体的训练 loss 与梯度。
    目的：证明变体的改动在训练图里起作用（冒烟的三位小数只能给出 |差| < 0.001 的界——dyi 上就出现过前 300 步四位小数全同）。
    同一个模型重复同一步必须逐位相同（这里当场核对），所以两个臂之间的差都来自变体的改动。
    判定（机械）：① 若初始权重逐位相同则打印 same init，不同则列出不同的张量（是否应当相同由该变体的预注册说明）；
    ② 同一个模型重复一步逐位相同；③ 第 1 步 loss 或至少一个梯度张量不同；④ 到第 100 步 loss 不再逐位相同。输出 ab_<arch>.out。"""
import os
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

ARCH = os.environ.get('DYV_ARCH', 'v53dyi')
assert ARCH != 'v53dy'
torch.manual_seed(2024)
m_v = build(ARCH).cuda()
torch.manual_seed(2024)
m_d = build('v53dy').cuda()
sd_v, sd_d = m_v.state_dict(), m_d.state_dict()
extra_keys = sorted(set(sd_v) - set(sd_d))
missing_keys = sorted(set(sd_d) - set(sd_v))
shared_diff = [k for k in sd_d if k in sd_v and not torch.equal(sd_v[k], sd_d[k])]
same_init = not extra_keys and not missing_keys and not shared_diff
diff_names = shared_diff + ['+' + k for k in extra_keys] + ['-' + k for k in missing_keys]
del sd_v, sd_d
m_v.train()
m_d.train()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw]).cuda()
del raw
L = stream.numel()
opt_v = torch.optim.AdamW(m_v.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt_d = torch.optim.AdamW(m_d.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
SHOW = (1, 2, 3, 5, 10, 20, 50, 100)
print('变体 %s 对 v53dy | 初始权重逐位相同：%s | 参数 %s / %s%s' % (
    ARCH, same_init, f'{sum(p.numel() for p in m_v.parameters()):,}', f'{sum(p.numel() for p in m_d.parameters()):,}',
    '' if same_init else ' | 不同的张量 %d 个，例如 %s' % (len(diff_names), diff_names[:4])))
PATH = (O._TRITON_FUSE, O._FUSE_FLAPACK, O._TRITON_FUSE2, O._FUSE3, O._FLA_BF16_IN, O._CE_BF16_BWD, O._CE_BF16_GEMM)
print('数值路径：TRITON_FUSE %s | 融合打包 %s | FUSE2 %s | FUSE3 %s | FLA bf16 入 %s | CE bf16 反向 %s | CE bf16 GEMM %s' % PATH)


def fwd_bwd(m, opt, x, y, lr):
    for g in opt.param_groups:
        g['lr'] = lr
    opt.zero_grad(set_to_none=True)
    with AC:
        loss, _ = m.forward_loss(x, y, fused_ce=True)
    loss.backward()
    return loss.detach()


def grad_snapshot(m):
    return {n_: (None if p.grad is None else p.grad.clone()) for n_, p in m.named_parameters()}


def cmp_grads(a, b):
    diff, n = [], 0
    for k in a:
        if k not in b:
            continue
        if a[k] is None and b[k] is None:
            continue
        n += 1
        if a[k] is None or b[k] is None or not torch.equal(a[k], b[k]):
            rel = float('nan')
            if a[k] is not None and b[k] is not None:
                rel = ((a[k].float() - b[k].float()).norm() / (a[k].float().norm() + 1e-30)).item()
            diff.append((k, rel))
    return len(diff), n, diff


ok = True
n_tot = -1
for t in range(1, 101):
    lr = 3e-4 * t / 800
    ids = torch.stack([stream[(t * 977 + i * 3001) % (L - 385):][:385] for i in range(8)])
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    l_d = fwd_bwd(m_d, opt_d, x, y, lr)
    g_d = grad_snapshot(m_d)
    l_v = fwd_bwd(m_v, opt_v, x, y, lr)
    g_v = grad_snapshot(m_v)
    n_diff, n_tot, diff = cmp_grads(g_d, g_v)
    if t == 1:
        l_d2 = fwd_bwd(m_d, opt_d, x, y, lr)
        det_d = torch.equal(l_d, l_d2) and cmp_grads(g_d, grad_snapshot(m_d))[0] == 0
        l_v2 = fwd_bwd(m_v, opt_v, x, y, lr)
        det_v = torch.equal(l_v, l_v2) and cmp_grads(g_v, grad_snapshot(m_v))[0] == 0
        print('第 1 步：loss dy %.6f | %s %.6f | 逐位相同 %s' % (l_d.item(), ARCH, l_v.item(), torch.equal(l_d, l_v)))
        print('第 1 步：同一个模型重复一步逐位相同 → dy %s / %s %s → %s' % (det_d, ARCH, det_v, 'PASS' if (det_d and det_v) else 'FAIL'))
        ok &= det_d and det_v
        print('第 1 步的梯度：%d / %d 个共有张量不同' % (n_diff, n_tot))
        for k, rel in sorted(diff, key=lambda z: -z[1])[:8]:
            print('   %-64s 相对差 %.3e' % (k, rel))
        if n_diff > 8:
            print('   ……其余 %d 个略' % (n_diff - 8))
        extra_p = [k for k in g_v if k not in g_d]
        extra_nz = [(k, g_v[k].float().norm().item()) for k in extra_p if g_v[k] is not None and g_v[k].float().norm().item() > 0]
        if extra_p:
            print('第 1 步的新增参数梯度非零：%d / %d 个（例：%s）' % (
                len(extra_nz), len(extra_p), ', '.join('%s=%.2e' % x for x in extra_nz[:3])))
        c3 = n_diff >= 1 or len(extra_nz) >= 1 or not torch.equal(l_d, l_v)
        print('第 1 步：改动在训练图里起作用（loss 或至少一个梯度张量不同/新增参数有梯度）→ %s' % ('PASS' if c3 else 'FAIL'))
        ok &= c3
    if t in SHOW:
        print('第 %3d 步：loss dy %.6f | %s %.6f | 差 %+.6f（变体 − dy）| 梯度不同的张量 %d / %d' % (
            t, l_d.item(), ARCH, l_v.item(), (l_v - l_d).item(), n_diff, n_tot))
    opt_d.step()
    opt_v.step()
c4 = not torch.equal(l_d, l_v)
print('第 100 步：loss 不再逐位相同 → %s' % ('PASS' if c4 else 'FAIL'))
ok &= c4
print('DYVAR A/B %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
