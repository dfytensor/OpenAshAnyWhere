# -*- coding: utf-8 -*-
"""test_cm_moe_v3.py — OpenASH-SSD 阶段二 v3（等 FLOPs 拆分 + Top-1 有界门控 w ∈ [0.75, 1.25] + Aux-Loss-Free 偏置均衡）GPU 单元测试。
  1) 活跃参数与纯 GM-6 齐平（与 E 无关）
  2) 有界门控：所有路由权重落在 [0.75, 1.25]，均值 ≈ 1
  3) 路由器拿到真实梯度（纯归一化 Top-1「w≡1」时为 0——这是 v3 初稿的漏洞）
  4) 关死压力测试：80 步高学习率小批训练后，门控仍在界内且专家 down_w 没有被缩没
  5) 跨块严格因果性
  6) 裸盘 O_DIRECT 双缓冲与显存专家计算一致（bf16 1-ULP 内）
  7) E=64（701M，活跃 106.3M）完整训练步的显存与速度
"""
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from cm_moe_v3 import GDNCMMoEV3Wrapper                              # noqa: E402
from cm_moe import AsyncChunkExpertStreamer                         # noqa: E402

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

m0 = GDNCMMoEV3Wrapper(num_experts=0, init_seed=2024).cuda()
m4 = GDNCMMoEV3Wrapper(num_experts=4, init_seed=2024).cuda()
m64 = GDNCMMoEV3Wrapper(num_experts=64, init_seed=2024).cuda()
check('1) 等活跃参数量（与 E 无关）',
      abs(m4.active_params - m0.total_params) < 500_000 and abs(m64.active_params - m4.active_params) < 100_000,
      'cm3_0 %s | E=4 active %s | E=64 active %s (total %s)' % (
          f'{m0.total_params:,}', f'{m4.active_params:,}', f'{m64.active_params:,}', f'{m64.total_params:,}'))

m4.eval(); m64.eval()
gates = {}
for name, m in (('E=4', m4), ('E=64', m64)):
    with torch.no_grad(), AC:
        m(ids4[:, :-1])
        c = m._cm_ctx
        gates[name] = (c['gate_min'], c['gate_max'], c['mean_gate'])
# 界 [0.75, 1.25] 成立；被选中专家的 logit 是 E 个里的最大值，天然偏正（选择偏差），所以均值略高于 1 且随 E 缓增
check('2) 有界门控 w ∈ [0.75, 1.25]（均值因取最大值而略高于 1）',
      all(0.749 <= g[0] and g[1] <= 1.251 and 0.95 <= g[2] <= 1.25 for g in gates.values())
      and abs(gates['E=4'][2] - gates['E=64'][2]) <= 0.15,
      ' | '.join('%s min %.3f max %.3f mean %.3f' % (k, *v) for k, v in gates.items()))

m4.train()
opt4 = torch.optim.AdamW(m4.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
opt4.zero_grad(set_to_none=True)
with AC:
    lo, _ = m4.forward_loss(ids4[:, :-1], ids4[:, 1:])
lo.backward()
rg = m4.router_wrap.router.weight.grad
r_norm = 0.0 if rg is None else rg.float().norm().item()
check('3) 路由器拿到真实梯度（非零、有限）', r_norm > 0 and torch.isfinite(rg).all().item(), 'router grad norm %.3e' % r_norm)

dw0 = [el.down_w.detach().float().pow(2).mean().sqrt().item() for el in m4.expert_layers]
first = lo.item()
min_gate, last = 1.0, None
for it in range(80):
    opt4.zero_grad(set_to_none=True)
    with AC:
        lo, _ = m4.forward_loss(ids4[:, :-1], ids4[:, 1:])
    lo.backward()
    torch.nn.utils.clip_grad_norm_(m4.parameters(), 1.0)
    opt4.step()
    m4.update_balance_bias()
    min_gate = min(min_gate, m4._cm_ctx['gate_min'])
    last = lo.item()
dw1 = [el.down_w.detach().float().pow(2).mean().sqrt().item() for el in m4.expert_layers]
check('4) 80 步关死压力测试（lr 3e-3）', min_gate >= 0.749 and all(b > 0.5 * a for a, b in zip(dw0, dw1)) and last < first,
      'loss %.3f → %.3f | min gate %.3f | down_w RMS %s → %s' % (
          first, last, min_gate, [round(x, 4) for x in dw0], [round(x, 4) for x in dw1]))

old_tf32 = torch.backends.cuda.matmul.allow_tf32
torch.backends.cuda.matmul.allow_tf32 = False
with torch.no_grad():
    m4._cm_ctx['keep_route'] = True
    lg_o, _ = m4(ids4[:, :-1])
    route_o = m4._cm_ctx['last_route']
    m4._cm_ctx['keep_route'] = False
    h0_o = m4.router_wrap.block(m4.model.model.embeddings(ids4[:, :-1]))[0]
caus_ok, worst = True, 0.0
bitwise_ok = True
for c in (16, 31, 32, 48, 64, 100, 300):
    ids_p = ids4[:, :-1].clone()
    ids_p[:, c:] = (ids_p[:, c:] + 137) % 23000 + 1
    with torch.no_grad():
        lg_p, _ = m4(ids_p)
        h0_p = m4.router_wrap.block(m4.model.model.embeddings(ids_p))[0]
        r_before = [m_ * 32 - 16 for m_ in range(1, 12) if (m_ * 32 - 16) < c]
        r_eq = all(torch.equal(h0_o[:, p_], h0_p[:, p_]) for p_ in r_before)
        # 逐位核验：把路由固定成原序列的路由，则前面位置的 logits 必须逐位相同
        m4._cm_ctx['force_route'] = route_o
        lg_f, _ = m4(ids_p)
        m4._cm_ctx['force_route'] = None
    d32 = (lg_o[:, :c] - lg_p[:, :c]).abs().max().item()
    dc = (lg_o[:, c] - lg_p[:, c]).abs().max().item()
    worst = max(worst, d32)
    fw = (lg_o[:, :c] - lg_f[:, :c]).abs().max().item()
    bitwise_ok &= fw == 0.0
    caus_ok &= r_eq and (d32 < 5e-3) and (dc > 0.1)
torch.backends.cuda.matmul.allow_tf32 = old_tf32
check('5) 跨块严格因果性（固定路由时前缀逐位相同）', caus_ok and bitwise_ok,
      '路由输入逐位相等 + 固定路由前缀 |Δ|max = 0；自由路由时 %.2e（分组矩阵乘的批组成变化带来的舍入）' % worst)

with tempfile.TemporaryDirectory(dir='/tmp') as td:
    bp = os.path.join(td, 'cm3_4.bin')
    m4.export_experts_ssd_bin(bp)
    st = AsyncChunkExpertStreamer(bp, num_experts=4, hidden_size=768, expert_inter=1024)
    views = st.load_sync(2)
    ht = torch.randn(1, 1, 768, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        el0 = m4.expert_layers[0]
        ref_y = el0.forward_chunks(ht, torch.tensor([2], device='cuda'), torch.tensor([0.9], device='cuda'))
        got_y = el0.forward_single_buf(ht, *views[0], weight_scalar=0.9)
        diff_s = (ref_y.float() - got_y.float()).abs().max().item()
        scale_s = ref_y.float().abs().max().item()
    st.close()
check('6) 裸盘 O_DIRECT 双缓冲与显存专家计算一致（bf16：|Δ| ≤ 2^-7 × 输出幅值）', diff_s <= scale_s * (2 ** -7),
      '|Δ|max %.2e | 输出幅值 %.3f | 相对 %.2e' % (diff_s, scale_s, diff_s / max(scale_s, 1e-9)))

del m0, m4, opt4
torch.cuda.empty_cache()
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
check('7) E=64（701M，活跃 106.3M）完整训练步稳跑 24 GB', v64 < 22.0 and ms64 < 320.0, 'VRAM %.2f GB | %.1f ms/step' % (v64, ms64))
print('CM-MOE V3 TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
