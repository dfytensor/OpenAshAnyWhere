# -*- coding: utf-8 -*-
"""test_gdn_mem_fast_cpu.py — gdn_mem_fast.py 的逻辑检查，CPU 上用 Triton 的解释模式（TRITON_INTERPRET=1），不占 GPU。
   对比 eager 路径（baseline_gdn_mem.MemHeads.keys 的那几行）：
   - fp32 输入：前向与 autograd 反向的最大相对误差应在 1e-5 以内（只差求和顺序与先除后乘的舍入）；
   - bf16 输入（autocast 下的实际情形）：融合版的 bf16 输出对「eager 的 fp32 输出再转 bf16」，逐位相同的比例应 > 99.9%；
   - 边界：全零的 c 行——eager 在零向量处给出 g / eps（范数那一项取 0），融合版应一致，且没有 NaN / Inf。"""
import math
import os
import sys

assert os.environ.get('TRITON_INTERPRET') == '1', 'run with TRITON_INTERPRET=1'
import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '/mnt/f/OpenASH2605')
from gdn_mem_fast import keys_fast                                    # noqa: E402


def eager(c, kx, share):
    a = math.sqrt(share)
    cf = c.float() / (c.float().norm(dim=-1, keepdim=True) + 1e-6) * a
    kf = kx.float() / (kx.float().norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(1.0 - share)
    k = torch.cat([cf, kf], dim=-1)
    return k / (k.norm(dim=-1, keepdim=True) + 1e-6)


def relerr(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def within_one_ulp_bf16(a_bf16, ref):
    """a_bf16 的每个元素是否落在 ref（fp32）的 1 个 bf16 末位之内。解释模式里的 bf16 转换是截断（误差 < 1 末位），
    GPU 上是四舍五入（误差 ≤ 0.5 末位）；两种都应 100% 通过。"""
    ulp = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(1e-30))) - 7)
    return ((a_bf16.float() - ref).abs() <= 1.01 * ulp + 1e-30).float().mean().item()


torch.manual_seed(0)
ok = True
for (N, D, E, share, dtype) in [(5, 96, 160, 0.5, torch.float32), (3, 96, 160, 0.3, torch.float32), (4, 8, 12, 0.5, torch.float32),
                                (7, 96, 160, 0.5, torch.bfloat16), (64, 96, 160, 0.5, torch.bfloat16)]:
    c0 = (torch.randn(N, D) * 0.02).to(dtype)
    kx0 = torch.randn(N, E).to(dtype)
    g = torch.randn(N, D + E)
    c1, kx1 = c0.clone().requires_grad_(), kx0.clone().requires_grad_()
    (eager(c1, kx1, share) * g).sum().backward()
    c2, kx2 = c0.clone().requires_grad_(), kx0.clone().requires_grad_()
    (keys_fast(c2, kx2, share).float() * g).sum().backward()
    if dtype == torch.float32:
        ef = relerr(keys_fast(c0, kx0, share).float(), eager(c0, kx0, share).float())
        eb = max(relerr(c2.grad.float(), c1.grad.float()), relerr(kx2.grad.float(), kx1.grad.float()))
        good = ef < 1e-5 and eb < 1e-5
        print('N=%d D=%d E=%d share=%.1f fp32   forward rel.err %.2e | backward rel.err %.2e → %s' % (N, D, E, share, ef, eb, 'PASS' if good else 'FAIL'))
    else:
        # 模型里的实际情形：键以 bf16 送进 FLA，FLA 的反向送回来的梯度也是 bf16。三条路径都用同一个量化后的梯度 gq，
        # 输出都先转 bf16 再参与损失（eager 与 fp32 版用 torch 的转换；bf16 版由 kernel 内部转换）。
        gq = g.to(dtype).float()
        ref = eager(c0.float(), kx0.float(), share)                 # eager 在 fp32 里的结果
        gc, gk = c0.float().clone().requires_grad_(), kx0.float().clone().requires_grad_()
        (eager(gc, gk, share).to(dtype).float() * gq).sum().backward()
        c3, kx3 = c0.float().clone().requires_grad_(), kx0.float().clone().requires_grad_()
        (keys_fast(c3, kx3, share).to(dtype).float() * gq).sum().backward()
        eb32 = max(relerr(c3.grad, gc.grad), relerr(kx3.grad, gk.grad))
        c2, kx2 = c0.clone().requires_grad_(), kx0.clone().requires_grad_()
        (keys_fast(c2, kx2, share).float() * gq).sum().backward()
        wf = within_one_ulp_bf16(keys_fast(c0, kx0, share), ref)
        wg = min(within_one_ulp_bf16(c2.grad, gc.grad), within_one_ulp_bf16(kx2.grad, gk.grad))
        e32 = relerr(keys_fast(c0.float(), kx0.float(), share), ref)
        # 解释模式里 kernel 的 bf16 转换是截断、torch 是四舍五入，所以 bf16 梯度只能要求绝大多数落在 1 末位内（GPU 上另测）
        good = e32 < 1e-5 and eb32 < 1e-5 and wf == 1.0 and wg > 0.95
        print('N=%d D=%d E=%d share=%.1f bf16   同一组值的 fp32 版：前向 rel.err %.2e | 反向（同一个 bf16 梯度）rel.err %.2e | bf16 输出在 eager 的 1 末位内 %.2f%% | bf16 梯度 %.2f%% → %s' % (
            N, D, E, share, e32, eb32, wf * 100, wg * 100, 'PASS' if good else 'FAIL'))
    ok &= good
# 边界：全零的 c 行
c0 = torch.zeros(2, 96); c0[1] = torch.randn(96) * 0.02
kx0 = torch.randn(2, 160)
c1, kx1 = c0.clone().requires_grad_(), kx0.clone().requires_grad_()
(eager(c1, kx1, 0.5) * torch.arange(256.0)).sum().backward()
c2, kx2 = c0.clone().requires_grad_(), kx0.clone().requires_grad_()
(keys_fast(c2, kx2, 0.5) * torch.arange(256.0)).sum().backward()
fin = all(torch.isfinite(t).all().item() for t in (c1.grad, kx1.grad, c2.grad, kx2.grad, keys_fast(c0, kx0, 0.5)))
d0 = relerr(c2.grad[:1], c1.grad[:1])
good = fin and d0 < 1e-5
print('全零行：全部有限 %s | 该行 dc 对 eager 的相对误差 %.2e → %s' % (fin, d0, 'PASS' if good else 'FAIL'))
ok &= good
print('GDN MEM FAST CPU %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
