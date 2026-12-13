# -*- coding: utf-8 -*-
"""test_s_est_cpu.py — S-EST 离线稀疏记忆表的 CPU 单元测试与 1B 参数表真实速度基准（纯 CPU，不碰 GPU）。
  1) 因果性：篡改位置 c 及之后 token，位置 0..c-1 的全部 4 个哈希逐位不变
  2) 梯度正确性：OffloadSparseTable 的 gather 反向与标准 nn.Embedding 逐项一致（fp32 下误差 < 1e-6）
  3) Sparse AdamW 正确性：对命中行更新一步后，与标准 torch.optim.AdamW 逐项一致（误差 < 1e-6）
  4) SESTFusionBlock 第 0 步零增量与两步梯度流
  5) 真实规模基准：在 1B 参数表（7,864,320 × 128 bf16 = 6.0 GB RAM）上跑 bs32 × 384（12,288 tok × 4 = 49,152 查表）的
     gather + backward + Sparse AdamW 耗时与内存占用，确认训练期开销可控。
"""
import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from s_est_table import sest_hashes, OffloadSparseTable, SESTFusionBlock

ok = True
def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print('%s %s%s' % ('PASS' if cond else 'FAIL', name, (' | ' + detail) if detail else ''))

# 1) causality
torch.manual_seed(0)
ids = torch.randint(0, 23004, (4, 64))
h_a = sest_hashes(ids, 100003)
ids2 = ids.clone()
ids2[:, 30:] = torch.randint(0, 23004, (4, 34))
h_b = sest_hashes(ids2, 100003)
check('1) sest_hashes 严格因果性', torch.equal(h_a[:, :30], h_b[:, :30]) and not torch.equal(h_a[:, 30:], h_b[:, 30:]))

# 2) gradient & Sparse AdamW exact match vs nn.Embedding + torch.optim.AdamW (fp32)
M, D = 2048, 32
tbl = OffloadSparseTable(M, D, init_std=0.05, storage_dtype=torch.float32, seed=42)
emb = nn.Embedding(M, D)
with torch.no_grad():
    emb.weight.copy_(tbl.weight)
opt_ref = torch.optim.AdamW(emb.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

idx = torch.randint(0, M, (128,))
w_loss = torch.randn(128, D)
y_tbl = tbl.gather(idx)
(y_tbl * w_loss).sum().backward()
y_ref = emb(idx)
(y_ref * w_loss).sum().backward()
# Compare gradients on unique touched rows
uniq_t, g_t = tbl._pending_grads[0]
g_ref = emb.weight.grad.index_select(0, uniq_t)
g_diff = (g_t - g_ref).abs().max().item()
check('2) 稀疏 gather 反向梯度对 nn.Embedding', g_diff < 1e-6, 'max diff %.2e' % g_diff)

# Step both (no clip for exact AdamW equivalence)
n_upd = tbl.step(lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01, grad_clip=0.0)
opt_ref.step()
# Compare ONLY touched rows (dense AdamW also decays untouched rows; sparse AdamW only updates touched rows)
w_diff = (tbl.weight.index_select(0, uniq_t) - emb.weight.detach().index_select(0, uniq_t)).abs().max().item()
check('3) Sparse AdamW 对命中行更新与标准 AdamW 逐项一致', w_diff < 1e-6 and n_upd == uniq_t.numel(),
      'touched %d | max weight diff %.2e' % (n_upd, w_diff))

# 4) SESTFusionBlock step-0 identity & 2-step grads
fus = SESTFusionBlock(hidden_size=768, row_dim=128)
h_in = torch.randn(2, 16, 768, requires_grad=True)
rows4 = torch.randn(2, 16, 4, 128, requires_grad=True)
out0 = fus(h_in, rows4)
c4a = torch.equal(out0, h_in)
opt_f = torch.optim.AdamW(fus.parameters(), lr=1e-2)
(out0.pow(2).sum()).backward()
c4b = fus.W_v.weight.grad.norm().item() > 0
opt_f.step()
opt_f.zero_grad()
out1 = fus(h_in.detach(), rows4.detach().requires_grad_(True))
out1.pow(2).sum().backward()
c4c = fus.W_k.weight.grad.norm().item() > 0
check('4) SESTFusionBlock 第 0 步逐位恒等 + 两步梯度流', c4a and c4b and c4c,
      'step0_eq=%s step1_Wv=%s step2_Wk=%s' % (c4a, c4b, c4c))

# 5) 1B-param table (7,864,320 x 128 bf16) real training-step throughput on CPU
print('--- 正在构建 1B 参数 S-EST 表 (7,864,320 x 128 bf16)... ---', flush=True)
t_init = time.time()
tbl_1b = OffloadSparseTable(7_864_320, 128, init_std=0.02, storage_dtype=torch.bfloat16, seed=2024)
print('构建 1B 表耗时 %.2f s | 总参数 %s | RAM 占用 %.2f GB' % (
    time.time() - t_init, f'{tbl_1b.num_params:,}', tbl_1b.ram_bytes / 1e9), flush=True)

# Simulate realistic Zipf-like token stream bs32 x 384 (12,288 tok x 4 hashes = 49,152 lookups)
ids_big = torch.randint(0, 23004, (32, 384))
# make half tokens Zipf-clustered like natural language
ids_big[:, ::2] = torch.randint(0, 800, (32, 192))
flat = sest_hashes(ids_big, tbl_1b.num_rows).reshape(-1)
g_fake = torch.randn(flat.numel(), 128, dtype=torch.bfloat16)

# Warmup + 5 timed steps
for _ in range(2):
    tbl_1b.zero_grad()
    y = tbl_1b.gather(flat)
    y.backward(g_fake)
    tbl_1b.step(lr=3e-4)

t_g = t_b = t_s = 0.0
n_u = 0
for _ in range(5):
    tbl_1b.zero_grad()
    t0 = time.time()
    y = tbl_1b.gather(flat)
    t1 = time.time()
    y.backward(g_fake)
    t2 = time.time()
    n_u = tbl_1b.step(lr=3e-4)
    t3 = time.time()
    t_g += t1 - t0; t_b += t2 - t1; t_s += t3 - t2
print('5) 1B 参数表真实批 (bs32×384 = 49,152 查表, %d 唯一行) CPU 开销：gather %.1f ms | bwd %.1f ms | SparseAdamW %.1f ms | 合计 %.1f ms/步' % (
    n_u, t_g / 5 * 1e3, t_b / 5 * 1e3, t_s / 5 * 1e3, (t_g + t_b + t_s) / 5 * 1e3))
check('5) 1B 参数表每步 CPU 开销 < 100 ms', (t_g + t_b + t_s) / 5 * 1e3 < 100.0)
print('S-EST CPU TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
