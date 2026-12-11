# -*- coding: utf-8 -*-
"""ab_idshare.py — 发射前的 A/B（全精度）：同一种子（2024）、每一步同一批数据、dy@80k 的数值路径（run_ab_idshare.sh 设与链相同的环境变量）下，
    逐步比较 v53dy 与 v53dyi 的训练 loss 与梯度（随机初始化；两个臂各自做 AdamW，超参与训练相同；300 步）。
    起因：冒烟里两者第 1 / 100 / 200 / 300 步的 loss 三位小数全同（10.198 / 8.757 / 6.006 / 5.322），只有验证值差 0.001。
    三位小数只给出 |差| < 0.001 的界，证明不了开关在训练图里起作用。这里看：第 1 步的 loss 差与「梯度只在哪些张量上有差」、
    差异从第几步开始出现、到第 300 步有多大。同一个模型重复同一步必须逐位相同（这里当场核对），所以两个臂之间的差都来自开关。
    判定（机械）：① 同一个模型重复一步逐位相同；② 第 1 步至少有一个梯度张量不同；③ 到第 300 步 loss 不再逐位相同。输出 ab_idshare.out。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.manual_seed(2024)
m_i = build('v53dyi').cuda()
torch.manual_seed(2024)
m_d = build('v53dy').cuda()
sd_i, sd_d = m_i.state_dict(), m_d.state_dict()
same_init = sd_i.keys() == sd_d.keys() and all(torch.equal(sd_i[k], sd_d[k]) for k in sd_i)
del sd_i, sd_d
m_i.train()
m_d.train()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw]).cuda()
del raw
L = stream.numel()
opt_i = torch.optim.AdamW(m_i.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt_d = torch.optim.AdamW(m_d.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
SHOW = (1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300)
print('初始权重逐位相同：%s | 参数 %s / %s | 语料 %d 个 token' % (same_init, f'{sum(p.numel() for p in m_i.parameters()):,}',
                                                  f'{sum(p.numel() for p in m_d.parameters()):,}', L))
print('数值路径：TRITON_FUSE %s | 融合打包 %s | FUSE2 %s | FUSE3 %s | FLA bf16 入 %s | CE bf16 反向 %s | CE bf16 GEMM %s' % (
    O._TRITON_FUSE, O._FUSE_FLAPACK, O._TRITON_FUSE2, O._FUSE3, O._FLA_BF16_IN, O._CE_BF16_BWD, O._CE_BF16_GEMM))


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
    """返回 (不同的张量数, 参与比较的张量数, [(名字, 相对差)])；相对差 = ‖a−b‖ / ‖a‖。"""
    diff, n = [], 0
    for k in a:
        if a[k] is None and b[k] is None:
            continue
        n += 1
        if a[k] is None or b[k] is None or not torch.equal(a[k], b[k]):
            rel = float('nan')
            if a[k] is not None and b[k] is not None:
                rel = ((a[k].float() - b[k].float()).norm() / (a[k].float().norm() + 1e-30)).item()
            diff.append((k, rel))
    return len(diff), n, diff


ok = same_init
first_diff, first_step = None, None
for t in range(1, 301):
    lr = 3e-4 * t / 800
    ids = torch.stack([stream[(t * 977 + i * 3001) % (L - 385):][:385] for i in range(8)])
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    l_d = fwd_bwd(m_d, opt_d, x, y, lr)
    g_d = grad_snapshot(m_d)
    l_i = fwd_bwd(m_i, opt_i, x, y, lr)
    g_i = grad_snapshot(m_i)
    if t == 1:
        # 同一个模型重复同一步：必须逐位相同（否则两个臂之间的微小差无法归因）
        l_d2 = fwd_bwd(m_d, opt_d, x, y, lr)
        det_d = torch.equal(l_d, l_d2) and cmp_grads(g_d, grad_snapshot(m_d))[0] == 0
        l_i2 = fwd_bwd(m_i, opt_i, x, y, lr)
        det_i = torch.equal(l_i, l_i2) and cmp_grads(g_i, grad_snapshot(m_i))[0] == 0
        n_diff, n_tot, diff = cmp_grads(g_d, g_i)
        print('第 1 步：loss dy %.6f | dyi %.6f | 逐位相同 %s' % (l_d.item(), l_i.item(), torch.equal(l_d, l_i)))
        print('第 1 步：同一个模型重复一步逐位相同 → dy %s / dyi %s → %s' % (det_d, det_i, 'PASS' if (det_d and det_i) else 'FAIL'))
        ok &= det_d and det_i
        print('第 1 步的梯度：%d / %d 个张量不同' % (n_diff, n_tot))
        for k, rel in sorted(diff, key=lambda z: -z[1])[:12]:
            print('   %-64s 相对差 %.3e' % (k, rel))
        if n_diff > 12:
            print('   ……其余 %d 个略' % (n_diff - 12))
        c2 = n_diff >= 1 or not torch.equal(l_d, l_i)
        print('第 1 步：开关在训练图里起作用（至少一个梯度张量不同）→ %s' % ('PASS' if c2 else 'FAIL'))
        ok &= c2
    if first_diff is None and not torch.equal(l_d, l_i):
        first_diff, first_step = (l_d - l_i).item(), t
    if t in SHOW:
        n_diff = cmp_grads(g_d, g_i)[0]
        print('第 %3d 步：loss dy %.6f | dyi %.6f | 差 %+.6f（dyi − dy）| 梯度不同的张量 %d / %d' % (
            t, l_d.item(), l_i.item(), (l_i - l_d).item(), n_diff, n_tot))
    opt_d.step()
    opt_i.step()
print('loss 第一次不逐位相同是在第 %s 步（差 %s）' % (first_step, 'None' if first_diff is None else '%+.6e' % first_diff))
c3 = not torch.equal(l_d, l_i)
print('第 300 步：loss 不再逐位相同 → %s' % ('PASS' if c3 else 'FAIL'))
ok &= c3
print('IDSHARE A/B %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
