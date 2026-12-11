# -*- coding: utf-8 -*-
"""ab_gm4.py — 发射前的 A/B（全精度）：同一种子（2024）、每一步同一批数据、GM 系的数值路径（run_ab_gm4.sh 设与链相同的环境变量）下，
    逐步比较 gdnm3 与 gdnm4 的训练 loss 与梯度（随机初始化；两个臂各自做 AdamW，超参与训练相同；100 步）。
    目的：证明构造开关 identity_share=0.35 在**训练图**里起作用——冒烟的三位小数只能给出 |差| < 0.001 的界（dyi 上就出现过四位小数全同）。
    同一个模型重复同一步必须逐位相同（这里当场核对），所以两个臂之间的差都来自开关。
    判定（机械）：① 初始权重逐位相同（开关只是一个浮点属性，不消耗随机数）；② 同一个模型重复一步逐位相同；
    ③ 第 1 步至少有一个梯度张量不同；④ 到第 100 步 loss 不再逐位相同。输出 ab_gm4.out。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import baseline_gdn_mem as G                                       # noqa: E402

torch.manual_seed(2024)
m_4 = build('gdnm4').cuda()
torch.manual_seed(2024)
m_3 = build('gdnm3').cuda()
sd_4, sd_3 = m_4.state_dict(), m_3.state_dict()
same_init = sd_4.keys() == sd_3.keys() and all(torch.equal(sd_4[k], sd_3[k]) for k in sd_4)
del sd_4, sd_3
shares = [l_.attn.mem.identity_share for l_ in m_4.model.model.layers]
m_4.train()
m_3.train()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw]).cuda()
del raw
L = stream.numel()
opt_4 = torch.optim.AdamW(m_4.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt_3 = torch.optim.AdamW(m_3.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
SHOW = (1, 2, 3, 5, 10, 20, 50, 100)
print('初始权重逐位相同：%s | 参数 %s / %s（GDN %s）| gdnm4 各层的 identity_share %s' % (
    same_init, f'{sum(p.numel() for p in m_4.parameters()):,}', f'{sum(p.numel() for p in m_3.parameters()):,}', f'{G.GDN_PARAMS:,}', shares))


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


ok = same_init and all(s == 0.35 for s in shares)
n_tot = -1
for t in range(1, 101):
    lr = 3e-4 * t / 800
    ids = torch.stack([stream[(t * 977 + i * 3001) % (L - 385):][:385] for i in range(8)])
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    l_3 = fwd_bwd(m_3, opt_3, x, y, lr)
    g_3 = grad_snapshot(m_3)
    l_4 = fwd_bwd(m_4, opt_4, x, y, lr)
    g_4 = grad_snapshot(m_4)
    n_diff, n_tot, diff = cmp_grads(g_3, g_4)
    if t == 1:
        # 同一个模型重复同一步：必须逐位相同（否则两个臂之间的微小差无法归因）
        l_3b = fwd_bwd(m_3, opt_3, x, y, lr)
        det_3 = torch.equal(l_3, l_3b) and cmp_grads(g_3, grad_snapshot(m_3))[0] == 0
        l_4b = fwd_bwd(m_4, opt_4, x, y, lr)
        det_4 = torch.equal(l_4, l_4b) and cmp_grads(g_4, grad_snapshot(m_4))[0] == 0
        print('第 1 步：loss gdnm3 %.6f | gdnm4 %.6f | 逐位相同 %s' % (l_3.item(), l_4.item(), torch.equal(l_3, l_4)))
        print('第 1 步：同一个模型重复一步逐位相同 → gdnm3 %s / gdnm4 %s → %s' % (det_3, det_4, 'PASS' if (det_3 and det_4) else 'FAIL'))
        ok &= det_3 and det_4
        print('第 1 步的梯度：%d / %d 个张量不同' % (n_diff, n_tot))
        for k, rel in sorted(diff, key=lambda z: -z[1])[:12]:
            print('   %-64s 相对差 %.3e' % (k, rel))
        if n_diff > 12:
            print('   ……其余 %d 个略' % (n_diff - 12))
        c3 = n_diff >= 1 or not torch.equal(l_3, l_4)
        print('第 1 步：开关在训练图里起作用（至少一个梯度张量不同）→ %s' % ('PASS' if c3 else 'FAIL'))
        ok &= c3
    if t in SHOW:
        print('第 %3d 步：loss gdnm3 %.6f | gdnm4 %.6f | 差 %+.6f（gdnm4 − gdnm3）| 梯度不同的张量 %d / %d' % (
            t, l_3.item(), l_4.item(), (l_4 - l_3).item(), n_diff, n_tot))
    opt_3.step()
    opt_4.step()
c4 = not torch.equal(l_3, l_4)
print('第 100 步：loss 不再逐位相同 → %s' % ('PASS' if c4 else 'FAIL'))
ok &= c4
print('GM4 A/B %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
