# -*- coding: utf-8 -*-
"""test_gdn_ptr.py — GM-6（arch gdnm6：纯官方 FLA GDN 主干 + 输出端上下文与连击门控直通词表指针 EST-PTR）的单元测试（GPU，约 30 秒）。
  1) 参数量 ≤ GDN 106,293,052；打印拆解；fc2 全零
  2) 第 0 步与 ptr_off=True 的 logits 逐位相同
  3) fc2 非零后 logits 改变，且只改变最多 2 个命中 token id 的 logit
  4) 因果性（fc2 非零）：改第 300 位及之后 token，前 300 位 logits 逐位不变（同时检验 streak 严格因果性）
  5) 两步训练（从零 fc2 开始，融合 AdamW）：第 1 步 fc2 梯度非零且有限；第 2 步 fc1 梯度非零且有限；全程无非有限梯度
  6) 完整训练步计时（bs32 × 384，10 步均值）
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
m = build('gdnm6').cuda()
n = sum(p.numel() for p in m.parameters())
ptr = m.model.est_ptr
ok = True

# 1) params & zero init
grp = {}
for name, p in m.named_parameters():
    key = ('GDN 主干·mixer' if '.attn.' in name else 'EST-PTR 门控' if 'est_ptr' in name
           else 'FFN' if '.mlp.' in name else '词嵌入' if 'embeddings' in name else '输出头' if 'lm_head' in name else '其他')
    grp[key] = grp.get(key, 0) + p.numel()
z_ok = float(ptr.fc2.weight.abs().max().item()) == 0.0 and float(ptr.fc2.bias.abs().max().item()) == 0.0
c1 = n <= GDN_PARAMS and z_ok
ok &= c1
print('1) gdnm6：参数 %s（GDN %s 的 %.2f%%）| inter %d | %s' % (
    f'{n:,}', f'{GDN_PARAMS:,}', n / GDN_PARAMS * 100, m.model.config.intermediate_size,
    ' | '.join('%s %s' % (k, f'{v:,}') for k, v in sorted(grp.items(), key=lambda x: -x[1]))))
print('   fc2 全零 %s → %s' % (z_ok, 'PASS' if c1 else 'FAIL'))

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 4 * 503, 503)]).cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)

# 2) step 0 bitwise equal to ptr_off=True
m.eval()
with torch.no_grad(), AC:
    lg0, _ = m(ids[:, :-1])
    m.model.ptr_off = True
    lg_off, _ = m(ids[:, :-1])
    m.model.ptr_off = False
c2 = torch.equal(lg0, lg_off)
ok &= c2
print('2) 第 0 步与 ptr_off=True 逐位相同 %s（|Δ|max %.3e）→ %s' % (
    c2, (lg0.float() - lg_off.float()).abs().max().item(), 'PASS' if c2 else 'FAIL'))

# 3) non-zero fc2 only modifies <= 2 vocab entries per token
with torch.no_grad():
    torch.manual_seed(7)
    ptr.fc2.weight.normal_(0.0, 0.2)
    ptr.fc2.bias.fill_(1.0)
with torch.no_grad(), AC:
    lg_nz, _ = m(ids[:, :-1])
diff_mask = (lg_nz != lg_off)
max_changed_per_tok = int(diff_mask.sum(dim=-1).max().item())
tot_changed = int(diff_mask.sum().item())
c3 = tot_changed > 0 and max_changed_per_tok <= 2
ok &= c3
print('3) fc2 非零后改动位置 %d 处 | 单 token 最多改 %d 个词表 logit（应 ≤ 2）→ %s' % (
    tot_changed, max_changed_per_tok, 'PASS' if c3 else 'FAIL'))

# 4) causality (including streak!)
ids2 = ids[:, :-1].clone()
ids2[:, 300:] = torch.randint(1, 23000, (4, 84), device='cuda')
with torch.no_grad(), AC:
    lg_a, _ = m(ids[:, :-1])
    lg_b, _ = m(ids2)
c4 = torch.equal(lg_a[:, :300], lg_b[:, :300])
ok &= c4
print('4) 因果性（含 streak，fc2 非零）：改第 300 位之后，前 300 位 logits 逐位不变 %s → %s' % (c4, 'PASS' if c4 else 'FAIL'))

# 5) 2-step training from zero fc2
m.train()
ptr.init_ptr()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt.zero_grad(set_to_none=True)
with AC:
    loss1, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
loss1.backward()
fc2_nz1 = (ptr.fc2.weight.grad is not None and ptr.fc2.weight.grad.float().norm().item() > 0
           and ptr.fc2.bias.grad is not None and ptr.fc2.bias.grad.float().norm().item() > 0)
bad1 = sum(1 for p in m.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
opt.step()

opt.zero_grad(set_to_none=True)
with AC:
    loss2, _ = m.forward_loss(ids[:, :-1], ids[:, 1:], fused_ce=True)
loss2.backward()
fc1_nz2 = (ptr.fc1.weight.grad is not None and ptr.fc1.weight.grad.float().norm().item() > 0)
bad2 = sum(1 for p in m.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
opt.step()
c5 = math.isfinite(loss1.item()) and math.isfinite(loss2.item()) and fc2_nz1 and fc1_nz2 and bad1 == 0 and bad2 == 0
ok &= c5
print('5) 两步训练：loss %.4f → %.4f | 第 1 步 fc2 非零 %s | 第 2 步 fc1 非零 %s | 非有限 %d → %s' % (
    loss1.item(), loss2.item(), fc2_nz1, fc1_nz2, bad1 + bad2, 'PASS' if c5 else 'FAIL'))

# 6) bs32 x 384 speed check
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
print('6) 完整训练步计时（bs32 × 384，10 步均值）：%.1f ms/步（对照纯 GDN 122–128 ms，GM-5 136–141 ms）' % ((time.time() - t0) / 10 * 1e3))
print('GDN PTR TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
