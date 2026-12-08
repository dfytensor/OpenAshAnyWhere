# -*- coding: utf-8 -*-
"""test_fused_glue_ops.py — fused_glue_ops 的单元测试（GPU 空闲时约 1 分钟）：融合内核对参考实现（模型里原来的 eager 写法）。
对每个形状：前向是否逐位相同、相对 L2 偏差、最大绝对差；反向各梯度的相对 L2 偏差；重复一次是否逐位可复现。
通过线：前向相对偏差 ≤ 1e-5，梯度相对偏差 ≤ 1e-4，且两次调用逐位相同。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import fused_glue_ops as FG                                          # noqa: E402

DEV = 'cuda'
torch.manual_seed(0)
ok_all = True
print('%-30s | %-6s | %-104s | 结论' % ('用例', '前向', '梯度相对 L2 偏差（最大绝对差）'))


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item(), (a - b).abs().max().item()


def row(tag, same, items, thr, extra=''):
    global ok_all
    worst = max(v[0] / thr[n] for n, v in items) if items else 0.0     # 以「相对各自阈值的倍数」取最大
    good = same[1] <= thr['fwd'] and worst <= 1.0 and same[2]
    ok_all &= good
    print('%-30s | %-6s | %-104s | %s%s' % (
        tag, '逐位相同' if same[0] else '%.1e' % same[1],
        ' ; '.join('%s %.1e (线 %.0e)' % (n, v[0], thr[n]) for n, v in items)[:104], 'PASS' if good else 'FAIL', extra))


# ---- MoE 加权求和 ----
for B, S, D in ((2, 17, 768), (4, 128, 768), (2, 384, 768), (3, 65, 192)):
    e1 = (torch.randn(B, S, D, device=DEV) * 0.5).to(torch.bfloat16)
    e2 = (torch.randn(B, S, D, device=DEV) * 0.5).to(torch.bfloat16)
    w = torch.softmax(torch.randn(B, S, 2, device=DEV), -1)
    w1, w2 = w[..., 0:1].contiguous(), w[..., 1:2].contiguous()
    G = torch.randn(B, S, D, device=DEV)
    outs = []
    for fn in (FG.moe2_mix_ref, FG.moe2_mix):
        a1, a2, b1, b2 = (t.detach().clone().requires_grad_() for t in (e1, e2, w1, w2))
        y = fn(a1, a2, b1, b2)
        (y * G).sum().backward()
        outs.append((y.detach(), a1.grad, a2.grad, b1.grad, b2.grad))
    f1, f2 = FG.moe2_mix(e1, e2, w1, w2), FG.moe2_mix(e1, e2, w1, w2)
    row('MoE mix B%d S%d D%d' % (B, S, D),
        (torch.equal(outs[0][0], outs[1][0]), rel(outs[1][0], outs[0][0])[0], torch.equal(f1, f2)),
        [(n, rel(gf, gr)) for n, gf, gr in zip(('ge1', 'ge2', 'gw1', 'gw2'), outs[1][1:], outs[0][1:])],
        {'fwd': 1e-6, 'ge1': 1e-6, 'ge2': 1e-6, 'gw1': 1e-5, 'gw2': 1e-5})

# ---- 短卷积块 ----
for B, S, D, K in ((2, 37, 64, 4), (2, 384, 768, 4), (3, 129, 96, 4), (2, 64, 768, 3), (1, 1024, 768, 4), (2, 384, 768, 2)):
    xn = torch.randn(B, S, D, device=DEV)
    w0 = torch.randn(D, 1, K, device=DEV) * 0.2
    g = torch.randn(D, device=DEV) * 0.3
    G = torch.randn(B, S, D, device=DEV)
    outs = []
    for fused in (False, True):
        conv = torch.nn.Conv1d(D, D, K, padding=K - 1, groups=D, bias=False).to(DEV)   # 与模型里同一种模块
        with torch.no_grad():
            conv.weight.copy_(w0)
        a, bg = xn.detach().clone().requires_grad_(), g.detach().clone().requires_grad_()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = FG.conv_block(a, conv.weight, bg) if fused else FG.conv_block_ref(a, conv, bg)
        (y * G).sum().backward()
        outs.append((y.detach(), a.grad, conv.weight.grad, bg.grad))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        f1, f2 = FG.conv_block(xn, w0, g), FG.conv_block(xn, w0, g)
    gw_f, gw_r = outs[1][2].float(), outs[0][2].float()
    # eager 的卷积跑在 bf16 上：权重的梯度先被舍成 bf16 再转回 fp32；融合内核给的是 fp32 的和。
    # 检验这个解释本身：把融合值舍成 bf16，应当逐元素还原 eager 的那个 bf16 张量（允许极少数恰在舍入边界上的元素不同）。
    same_bf16 = (gw_f.to(torch.bfloat16) == gw_r.to(torch.bfloat16)).float().mean().item()
    items = [(n, rel(gf, gr)) for n, gf, gr in zip(('gxn', 'gw', 'gg'), outs[1][1:], outs[0][1:])]
    row('conv block B%d S%d D%d K%d' % (B, S, D, K),
        (torch.equal(outs[0][0], outs[1][0]), rel(outs[1][0], outs[0][0])[0], torch.equal(f1, f2)),
        items, {'fwd': 1e-5, 'gxn': 1e-4, 'gw': 3e-3, 'gg': 1e-4},          # gw 的线单独放在 bf16 舍入的量级
        extra='  | 权重梯度：融合值舍成 bf16 后与 eager 逐元素相同 %.2f%%' % (same_bf16 * 100))
    ok_all &= same_bf16 >= 0.99

print()
print('FUSED GLUE OPS TEST %s' % ('PASS' if ok_all else 'FAIL'))
sys.exit(0 if ok_all else 1)
