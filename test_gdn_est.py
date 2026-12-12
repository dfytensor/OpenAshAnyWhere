# -*- coding: utf-8 -*-
"""test_gdn_est.py — GM-5（arch gdnm5：GDN 主干 + 带精确标签校验的双头 EST：2-gram + 3-gram，各 16384 槽位）的单元测试（GPU，约 30 秒）。
  1) 参数量 ≤ GDN 106,293,052；打印参数拆解与 intermediate_size；10 个 est_Ws 全零且形状 (96, 768)
  2) 第 0 步 est_off=True 与默认前向 logits 逐位相同
  3) est_Ws 非零后 logits 与 est_off=True 不同
  4) 因果性（est_Ws 非零：改位置 300 之后，前 300 位 logits 逐位不变）
  5) 两步训练（从零 est_Ws 开始，融合 AdamW）：第 1 步 10/10 est_Ws 梯度非零且有限；第 2 步 5/5 est_in 梯度非零且有限；全程无非有限梯度
  6) 速度参考（bs32 × 384，10 步，含裁剪与优化器）
"""
import math
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
from baseline_gdn_mem import GDN_PARAMS                            # noqa: E402

torch.manual_seed(2024)
m = build('gdnm5').cuda()
n = sum(p.numel() for p in m.parameters())
layers = m.model.model.layers
ests = [l_.attn.est for l_ in layers]
ok = True

# 1) params & zero init
grp = {}
for name, p in m.named_parameters():
    key = ('GDN 主干·mixer' if '.attn.attn.' in name else 'EST 旁路' if '.attn.est.' in name
           else 'FFN' if '.mlp.' in name else '词嵌入' if 'embeddings' in name else '输出头' if 'lm_head' in name else '其他')
    grp[key] = grp.get(key, 0) + p.numel()
ws_ok = all(len(e.est_Ws) == 2 and all(w.shape == (96, 768) and float(w.abs().max().item()) == 0.0 for w in e.est_Ws) for e in ests)
in_ok = all(e.est_in.weight.shape == (96, 768) and float(e.est_in.weight.std().item()) > 0.025 for e in ests)
c1 = n <= GDN_PARAMS and ws_ok and in_ok
ok &= c1
print('1) gdnm5：参数 %s（GDN %s 的 %.2f%%）| inter %d | %s' % (
    f'{n:,}', f'{GDN_PARAMS:,}', n / GDN_PARAMS * 100, m.model.config.intermediate_size,
    ' | '.join('%s %s' % (k, f'{v:,}') for k, v in sorted(grp.items(), key=lambda x: -x[1]))))
print('   10 个 est_Ws 全零 %s | 5 个 est_in 正常初始化 %s → %s' % (ws_ok, in_ok, 'PASS' if c1 else 'FAIL'))

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 4 * 503, 503)]).cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)

# 2) step 0 bitwise equal to est_off=True
m.eval()
with torch.no_grad(), AC:
    lg0, _ = m(ids[:, :-1])
    for l_ in layers:
        l_.attn.est_off = True
    lg_off, _ = m(ids[:, :-1])
    for l_ in layers:
        l_.attn.est_off = False
c2 = torch.equal(lg0, lg_off)
ok &= c2
print('2) 第 0 步与 est_off=True 逐位相同 %s（|Δ|max %.3e）→ %s' % (
    c2, (lg0.float() - lg_off.float()).abs().max().item(), 'PASS' if c2 else 'FAIL'))

# 3) non-zero est_Ws changes logits
with torch.no_grad():
    torch.manual_seed(7)
    for e in ests:
        for w in e.est_Ws:
            w.normal_(0.0, 0.05)
with torch.no_grad(), AC:
    lg_nz, _ = m(ids[:, :-1])
c3 = not torch.equal(lg_nz, lg_off)
ok &= c3
print('3) est_Ws 非零后 logits 改变 %s（|Δ|均值 %.3e）→ %s' % (
    c3, (lg_nz.float() - lg_off.float()).abs().mean().item(), 'PASS' if c3 else 'FAIL'))

# 4) causality (non-zero est_Ws)
ids2 = ids[:, :-1].clone()
ids2[:, 300:] = torch.randint(1, 23000, (4, 84), device='cuda')
with torch.no_grad(), AC:
    lg_a, _ = m(ids[:, :-1])
    lg_b, _ = m(ids2)
c4 = torch.equal(lg_a[:, :300], lg_b[:, :300])
ok &= c4
print('4) 因果性（est_Ws 非零）：改第 300 位之后，前 300 位 logits 逐位不变 %s → %s' % (c4, 'PASS' if c4 else 'FAIL'))

# 5) 2-step training from zero est_Ws
m.train()
with torch.no_grad():
    for e in ests:
        for w in e.est_Ws:
            w.zero_()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt.zero_grad(set_to_none=True)
with AC:
    loss1, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
loss1.backward()
ws_nz1 = sum(1 for e in ests for w in e.est_Ws if w.grad is not None and w.grad.float().norm().item() > 0)
bad1 = sum(1 for p in m.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
opt.step()

opt.zero_grad(set_to_none=True)
with AC:
    loss2, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
loss2.backward()
in_nz2 = sum(1 for e in ests if e.est_in.weight.grad is not None and e.est_in.weight.grad.float().norm().item() > 0)
bad2 = sum(1 for p in m.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
opt.step()
c5 = math.isfinite(loss1.item()) and math.isfinite(loss2.item()) and ws_nz1 == 10 and in_nz2 == 5 and bad1 == 0 and bad2 == 0
ok &= c5
print('5) 两步训练：loss %.4f → %.4f | 第 1 步 est_Ws 梯度非零 %d/10 | 第 2 步 est_in 梯度非零 %d/5 | 非有限 %d → %s' % (
    loss1.item(), loss2.item(), ws_nz1, in_nz2, bad1 + bad2, 'PASS' if c5 else 'FAIL'))

# 6) bs32 x 384 speed check (5 warmup + 10 timed)
ids32 = torch.stack([stream[i:i + 385] for i in range(2000, 2000 + 32 * 503, 503)]).cuda()
for _ in range(5):
    opt.zero_grad(set_to_none=True)
    with AC:
        lo, _ = m.forward_loss(ids32[:, :-1], ids32[:, 1:], fused_ce=True)
    lo.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    opt.zero_grad(set_to_none=True)
    with AC:
        lo, _ = m.forward_loss(ids32[:, :-1], ids32[:, 1:], fused_ce=True)
    lo.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
torch.cuda.synchronize()
print('6) 完整训练步计时（bs32 × 384，10 步均值）：%.1f ms/步（对照纯 GDN 约 122–128 ms，GM-3 约 146–155 ms）' % ((time.time() - t0) / 10 * 1e3))
print('GDN EST TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
