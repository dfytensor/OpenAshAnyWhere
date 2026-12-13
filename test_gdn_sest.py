# -*- coding: utf-8 -*-
"""test_gdn_sest.py — GDNSESTWrapper（GM-6 + 1B 主机 RAM / SSD 稀疏记忆表 S-EST）的完整 GPU 验收测试。
  1) 参数与显存：sest_1b 总参数 1.11B，GPU 参数仅多 393,216；与 sest_0 的峰值训练显存几乎持平
  2) 第 0 步逐位相同：sest_1b 与 sest_0（纯 GM-6）logits 逐位相等（|Δ|max = 0）
  3) 因果性（非零 W_v）：篡改位置 300 之后，前 300 位 logits 逐位不变
  4) 两步训练：W_v、W_k、sest_table 均正常更新，无 NaN/Inf
  5) RAM 表 vs 落盘 NVMe 异步预取读取器：前向 logits 逐位完全一致（|Δ|max = 0）
  6) 真实训练步速度（bs32 × 384）：sest_0 vs sest_1b 交替实测 ms/步 与峰值显存
"""
import math
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from gdn_sest import GDNSESTWrapper

ok = True
def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print('%s %s%s' % ('PASS' if cond else 'FAIL', name, (' | ' + detail) if detail else ''), flush=True)

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids4 = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 4 * 503, 503)]).cuda()
ids32 = torch.stack([stream[i:i + 385] for i in range(2000, 2000 + 32 * 503, 503)]).cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)

m0 = GDNSESTWrapper(sest_rows=0, init_seed=2024).cuda()
# 先用 50M 表做功能与 SSD 导出一致测试（快速），最后单独建 1B 表测显存与速度
m50 = GDNSESTWrapper(sest_rows=393_216, init_seed=2024).cuda()
check('1) 构造与参数量', m0.gpu_params == 105_949_310 and m50.gpu_params == m0.gpu_params + 393_216 and m50.total_params == m50.gpu_params + 393_216 * 128,
      'GPU %s | total %s' % (f'{m50.gpu_params:,}', f'{m50.total_params:,}'))

# 2) step 0 bitwise equal to pure GM-6
m0.eval(); m50.eval()
with torch.no_grad(), AC:
    lg0, _ = m0(ids4[:, :-1])
    lg50, _ = m50(ids4[:, :-1])
check('2) 第 0 步与纯 GM-6 逐位相同', torch.equal(lg0, lg50), '|Δ|max %.2e' % (lg0.float() - lg50.float()).abs().max().item())

# 3) causality with non-zero W_v
fus = m50.model.model.layers[1].fusion
with torch.no_grad():
    torch.manual_seed(7)
    fus.W_v.weight.normal_(0.0, 0.05)
ids4_p = ids4[:, :-1].clone()
ids4_p[:, 300:] = torch.randint(1, 23000, (4, 84), device='cuda')
with torch.no_grad(), AC:
    lg_a, _ = m50(ids4[:, :-1])
    lg_b, _ = m50(ids4_p)
check('3) 因果性（非零 W_v）：改位置 300 后前 300 位 logits 逐位不变',
      torch.equal(lg_a[:, :300], lg_b[:, :300]) and not torch.equal(lg_a, lg0))

# 4) SSD binary export + AsyncSSDSESTReader bitwise match vs Host RAM table
with tempfile.TemporaryDirectory(dir='/mnt/e/OpenASH_loom') as td:
    bin_p = os.path.join(td, 'sest_50m.bin')
    m50.sest_table.export_ssd_bin(bin_p)
    m50.attach_ssd_reader(bin_p, workers=4)
    with torch.no_grad(), AC:
        lg_ssd, _ = m50(ids4[:, :-1])
    m50.ssd_reader.close(); m50.ssd_reader = None; m50._sest_ctx['ssd_reader'] = None
    check('4) 落盘 NVMe 异步预取前向与 RAM 表逐位相等', torch.equal(lg_a, lg_ssd),
          '|Δ|max %.2e' % (lg_a.float() - lg_ssd.float()).abs().max().item())

# 5) 2-step training (W_v, W_k, OffloadSparseTable all receive finite non-zero updates)
m50.train()
fus.init_fusion()
opt = torch.optim.AdamW(m50.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
w_before = m50.sest_table.weight.clone()
for st in (1, 2):
    opt.zero_grad(set_to_none=True)
    m50.sest_table.zero_grad()
    with AC:
        lo, _ = m50.forward_loss(ids4[:, :-1], ids4[:, 1:])
    lo.backward()
    if st == 1:
        wv_nz = fus.W_v.weight.grad is not None and fus.W_v.weight.grad.float().norm().item() > 0
    else:
        wk_nz = fus.W_k.weight.grad is not None and fus.W_k.weight.grad.float().norm().item() > 0
    bad = sum(1 for p in m50.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
    opt.step()
    n_u = m50.sest_table.step(lr=3e-3, weight_decay=0.0)
n_changed = int((m50.sest_table.weight != w_before).any(dim=-1).sum().item())
check('5) 两步训练（GPU AdamW + CPU Sparse AdamW）', wv_nz and wk_nz and bad == 0 and n_changed > 0 and math.isfinite(lo.item()),
      'step1_Wv=%s step2_Wk=%s bad=%d table_rows_changed=%d' % (wv_nz, wk_nz, bad, n_changed))

# 6) Speed & VRAM comparison: sest_0 (106M) vs sest_1b (1.11B total = 106M GPU + 1.01B CPU RAM) at bs32 x 384
del m50, opt, w_before
torch.cuda.empty_cache()

def bench_train(model, label, steps=8):
    model.train()
    opt_ = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        opt_.zero_grad(set_to_none=True)
        if model.sest_table is not None:
            model.sest_table.zero_grad()
        with AC:
            lo_, _ = model.forward_loss(ids32[:, :-1], ids32[:, 1:])
        lo_.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_.step()
        if model.sest_table is not None:
            model.sest_table.step(lr=3e-3, weight_decay=0.0)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        opt_.zero_grad(set_to_none=True)
        if model.sest_table is not None:
            model.sest_table.zero_grad()
        with AC:
            lo_, _ = model.forward_loss(ids32[:, :-1], ids32[:, 1:])
        lo_.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_.step()
        if model.sest_table is not None:
            model.sest_table.step(lr=3e-3, weight_decay=0.0)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / steps * 1e3
    vram = torch.cuda.max_memory_allocated() / 1e9
    print('   %-14s | total %13s | GPU %11s | %.1f ms/step | peak VRAM %.2f GB' % (
        label, f'{model.total_params:,}', f'{model.gpu_params:,}', ms, vram), flush=True)
    del opt_
    return ms, vram

ms0, v0 = bench_train(m0, 'sest_0 (GM-6)')
del m0; torch.cuda.empty_cache()
m1b = GDNSESTWrapper(sest_rows=7_864_320, init_seed=2024).cuda()
ms1b, v1b = bench_train(m1b, 'sest_1b (1.11B)')
check('6) 1.11B 参数模型显存增量 < 0.30 GB 且单步 < 220 ms', (v1b - v0) < 0.30 and ms1b < 220.0,
      'ΔVRAM %+.2f GB | %.1f vs %.1f ms/step' % (v1b - v0, ms1b, ms0))
print('GDN S-EST TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
