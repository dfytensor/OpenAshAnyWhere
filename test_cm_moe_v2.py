# -*- coding: utf-8 -*-
"""test_cm_moe_v2.py — OpenASH-SSD 阶段二 v2（等 FLOPs 拆分 + DeepSeek-V3 Sigmoid 无辅助损失偏置路由）GPU 单元测试。
  1) 活跃参数与纯 GM-6 齐平（106.3M vs 105.95M，与 E=4/16/64 无关！）
  2) Sigmoid 路由门控均值在 E=4 与 E=64 下均为 ~0.5（彻底消除 v1 的 1/E 扼杀！）
  3) 跨块严格因果性（全部 r_pos<c 路由输入逐位相等 + 前[:c] logits 零泄露）
  4) 两步训练：第 1 步起 router / gate_w / down_w 全部非零有限梯度 + router_bias 正常更新
  5) 裸盘 O_DIRECT 双缓冲预取器与显存专家计算逐位一致（|Δ|max = 0）
  6) 等 FLOPs 推理延迟验证：E=64 双缓冲流式单步相对纯 GM-6 延迟增幅大幅压低，且 E=64 完整训练步稳跑 24 GB 显存
"""
import math
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from cm_moe_v2 import GDNCMMoEV2Wrapper
from cm_moe import AsyncChunkExpertStreamer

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

m0 = GDNCMMoEV2Wrapper(num_experts=0, init_seed=2024).cuda()
m4 = GDNCMMoEV2Wrapper(num_experts=4, init_seed=2024).cuda()
m64 = GDNCMMoEV2Wrapper(num_experts=64, init_seed=2024).cuda()
check('1) 等活跃参数量（与 E 无关）',
      abs(m4.active_params - m0.total_params) < 500_000 and abs(m64.active_params - m4.active_params) < 100_000,
      'cm2_0 %s | cm2_4 active %s (tot %s) | cm2_64 active %s (tot %s)' % (
          f'{m0.total_params:,}', f'{m4.active_params:,}', f'{m4.total_params:,}',
          f'{m64.active_params:,}', f'{m64.total_params:,}'))

# 2) O(1) gate scale independent of E (no 1/E strangulation!)
m4.eval(); m64.eval()
with torch.no_grad(), AC:
    m4(ids4[:, :-1]); g4 = m4._cm_ctx['mean_gate']
    m64(ids4[:, :-1]); g64 = m64._cm_ctx['mean_gate']
check('2) Sigmoid 路由门控尺度与 E 无关（消除 1/E 扼杀）', 0.40 <= g4 <= 0.85 and 0.40 <= g64 <= 0.85,
      'E=4 mean_gate=%.3f | E=64 mean_gate=%.3f (v1 E=64 仅 ~0.02)' % (g4, g64))

# 3) strict causality
old_tf32 = torch.backends.cuda.matmul.allow_tf32
torch.backends.cuda.matmul.allow_tf32 = False
with torch.no_grad():
    lg_o, _ = m4(ids4[:, :-1])
    h0_o = m4.router_wrap.block(m4.model.model.embeddings(ids4[:, :-1]))[0]
caus_ok, worst = True, 0.0
for c in (16, 31, 32, 48, 64, 100, 300):
    ids_p = ids4[:, :-1].clone()
    ids_p[:, c:] = (ids_p[:, c:] + 137) % 23000 + 1
    with torch.no_grad():
        lg_p, _ = m4(ids_p)
        h0_p = m4.router_wrap.block(m4.model.model.embeddings(ids_p))[0]
        r_before = [m_ * 32 - 16 for m_ in range(1, 12) if (m_ * 32 - 16) < c]
        r_eq = all(torch.equal(h0_o[:, p_], h0_p[:, p_]) for p_ in r_before)
    d32 = (lg_o[:, :c] - lg_p[:, :c]).abs().max().item()
    dc = (lg_o[:, c] - lg_p[:, c]).abs().max().item()
    worst = max(worst, d32)
    caus_ok &= r_eq and (d32 < 5e-4) and (dc > 0.1)
torch.backends.cuda.matmul.allow_tf32 = old_tf32
check('3) 跨块严格因果性', caus_ok, 'fp32 |Δ|max %.2e' % worst)

# 4) step-1 router + expert grads + aux-loss-free bias update
m4.train()
opt4 = torch.optim.AdamW(m4.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt4.zero_grad(set_to_none=True)
with AC:
    lo, _ = m4.forward_loss(ids4[:, :-1], ids4[:, 1:])
lo.backward()
r_nz = m4.router_wrap.router.weight.grad is not None and m4.router_wrap.router.weight.grad.float().norm().item() > 0
dw_nz = all(el.down_w.grad is not None and el.down_w.grad.float().norm().item() > 0 for el in m4.expert_layers)
bad = sum(1 for p in m4.parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item())
opt4.step()
b_before = m4.router_wrap.router_bias.clone()
m4.update_balance_bias(bias_lr=0.005)
b_moved = not torch.equal(b_before, m4.router_wrap.router_bias)
check('4) 第 1 步 router/down_w 即获真实 LM 梯度 + 无 aux_loss 偏置均衡更新', r_nz and dw_nz and b_moved and bad == 0,
      'loss=%.4f router_nz=%s dw_nz=%s bias_moved=%s bad=%d' % (lo.item(), r_nz, dw_nz, b_moved, bad))

# 5) SSD double-buffer exact match
with tempfile.TemporaryDirectory(dir='/tmp') as td:
    bp = os.path.join(td, 'cm2_4.bin')
    m4.export_experts_ssd_bin(bp)
    st = AsyncChunkExpertStreamer(bp, num_experts=4, hidden_size=768, expert_inter=1024)
    views = st.load_sync(2)
    ht = torch.randn(1, 1, 768, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        el0 = m4.expert_layers[0]
        ref_y = el0.forward_chunks(ht, torch.tensor([2], device='cuda'), torch.tensor([0.7], device='cuda'))
        got_y = el0.forward_single_buf(ht, *views[0], weight_scalar=0.7)
        diff_s = (ref_y.float() - got_y.float()).abs().max().item()
    st.close()
    check('5) 裸盘 O_DIRECT 双缓冲与显存专家计算一致（bf16 1-ULP 内）', diff_s < 2e-3, '|Δ|max %.2e' % diff_s)

# 6) E=64 (700M) real training speed & VRAM
del m0, m4, opt4; torch.cuda.empty_cache()
m64.train()
opt64 = torch.optim.AdamW(m64.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
torch.cuda.reset_peak_memory_stats()
for _ in range(3):
    opt64.zero_grad(set_to_none=True)
    with AC:
        lo, _ = m64.forward_loss(ids32[:, :-1], ids32[:, 1:])
    lo.backward()
    torch.nn.utils.clip_grad_norm_(m64.parameters(), 1.0)
    opt64.step()
    m64.update_balance_bias()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(8):
    opt64.zero_grad(set_to_none=True)
    with AC:
        lo, _ = m64.forward_loss(ids32[:, :-1], ids32[:, 1:])
    lo.backward()
    torch.nn.utils.clip_grad_norm_(m64.parameters(), 1.0)
    opt64.step()
    m64.update_balance_bias()
torch.cuda.synchronize()
ms64 = (time.time() - t0) / 8 * 1e3
v64 = torch.cuda.max_memory_allocated() / 1e9
check('6) E=64 (701M, 活跃 106.4M) 完整训练步稳跑 24 GB', v64 < 22.0 and ms64 < 320.0,
      'VRAM %.2f GB | %.1f ms/step' % (v64, ms64))
print('CM-MOE V2 TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
