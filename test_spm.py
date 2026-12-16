# -*- coding: utf-8 -*-
"""test_spm.py — spm.py（乘积键记忆层）CPU 单元测试：
  1) 乘积键分解 top-k 与穷举逐位一致；
  2) GpuSparseTable 稀疏梯度与稠密参考版逐位一致 + 逐行稀疏 Adam 与 torch.optim.Adam 逐位一致；
  3) W_o 零初始化第 0 步恒等、第 1 步 W_o 获真实梯度、第 2 步全链路（含 W_q/k1/k2/log_scale/W_g/V）梯度非零；
  4) GDNPKMWrapper 活跃参数严格等规模（≤ GDN 106.27M）、总参数 ≈ 643M、查询样本初始化、利用率统计、续训状态往返；
  5) bf16 SSD 裸文件导出 + AsyncSSDPKMReader（缓冲读与 O_DIRECT 4 KB 对齐读）逐位一致。
运行：CUDA_VISIBLE_DEVICES= wsl_venv/bin/python test_spm.py
"""
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from spm import ProductKeyMemory, GpuSparseTable, GDNPKMWrapper, AsyncSSDPKMReader, _rms  # noqa: E402

ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print('%s %-46s %s' % ('PASS' if cond else 'FAIL', name, detail), flush=True)


torch.manual_seed(1234)

# 1. 乘积键分解 top-k（含非零 bias_k1/bias_k2 与 q_mean/q_var）与穷举逐位一致
pkm_small = ProductKeyMemory(hidden_size=64, n_side=32, d_half=16, d_v=32, k=6, device='cpu', seed=7)
with torch.no_grad():
    pkm_small.q_mean.normal_(0.0, 0.3)
    pkm_small.q_var.uniform_(0.5, 2.0)
    pkm_small.bias_k1.normal_(0.0, 0.25)
    pkm_small.bias_k2.normal_(0.0, 0.25)
h_in = torch.randn(19, 64)
hn = pkm_small.norm(h_in)
rows_fast, p_fast = pkm_small.lookup(hn)
with torch.no_grad():
    q = pkm_small._whiten_q(pkm_small.W_q(hn).float().view(-1, 2, 16))
    sc = torch.exp(pkm_small.log_scale.float().clamp(-4.0, 4.0))
    s1 = (_rms(q[:, 0]) * (sc[0] * 16 ** -0.5)) @ _rms(pkm_small.k1.float()).t()
    s2 = (_rms(q[:, 1]) * (sc[1] * 16 ** -0.5)) @ _rms(pkm_small.k2.float()).t()
    full_sel = ((s1 + pkm_small.bias_k1[None, :])[:, :, None] + (s2 + pkm_small.bias_k2[None, :])[:, None, :]).reshape(19, 32 * 32)
    full_unbiased = (s1[:, :, None] + s2[:, None, :]).reshape(19, 32 * 32)
    _, rows_ref = full_sel.topk(6, dim=-1)
    p_ref = torch.softmax(full_unbiased.gather(1, rows_ref), dim=-1)
check('1. product-key top-k (biased sel) == brute force',
      torch.equal(rows_fast, rows_ref) and (p_fast - p_ref).abs().max().item() < 1e-6,
      'max|dp|=%.2e' % (p_fast - p_ref).abs().max().item())

# 1b. 逐位因果性：train() 与 eval() 模式下修改后半段 token，前半段输出完全不变（零跨位置泄露）
with torch.no_grad():
    pkm_small.W_o.weight.normal_(0.0, 0.05)
x_a = torch.randn(3, 16, 64)
x_b = x_a.clone()
x_b[:, 8:, :] = torch.randn(3, 8, 64) * 5.0
for mode_name, is_tr in (('train', True), ('eval', False)):
    pkm_small.train(is_tr)
    ya = pkm_small(x_a)[:, :8, :]
    yb = pkm_small(x_b)[:, :8, :]
    diff_c = (ya - yb).abs().max().item()
    check('1b. bitwise causality (%s mode, prefix |d|==0)' % mode_name, diff_c == 0.0, 'max|d|=%.2e' % diff_c)

# 2. 稀疏梯度与稠密参考版逐位一致 + 逐行稀疏 Adam 与 torch.optim.Adam 精确一致
tbl = GpuSparseTable(64, 16, init_std=0.05, device='cpu', seed=99)
v_dense = torch.nn.Parameter(tbl.V.clone())
idx_seq = [torch.tensor([3, 7, 3, 12]), torch.tensor([7, 0, 7, 19]), torch.tensor([3, 7, 12, 19])]
# 2a) 单步梯度一致性
g_w = torch.randn(4, 16)
out_sp = tbl.gather(idx_seq[0])
(out_sp * g_w).sum().backward()
out_dn = v_dense.index_select(0, idx_seq[0])
(out_dn * g_w).sum().backward()
u0, inv0 = torch.unique(idx_seq[0], return_inverse=True)
g_sp = torch.zeros(u0.numel(), 16)
g_sp.index_add_(0, inv0, tbl._pending[0][1])
g_ref = v_dense.grad.index_select(0, u0)
check('2a. sparse backward == dense index_select',
      (g_sp - g_ref).abs().max().item() < 1e-6,
      'max|dg|=%.2e' % (g_sp - g_ref).abs().max().item())

# 2b) 多步逐行稀疏 Adam：行 7 被更新 3 次，行 3 被更新 2 次，行 0 被更新 1 次，行 5 从未更新
tbl2 = GpuSparseTable(64, 16, init_std=0.05, device='cpu', seed=99)
# 给每个测试行建独立 Adam（只在被命中时 step）作逐行精确对照
ref_rows = {r: torch.nn.Parameter(tbl2.V[r].clone()) for r in (0, 3, 5, 7, 12, 19)}
ref_opts = {r: torch.optim.Adam([p], lr=1e-2, betas=(0.9, 0.95), eps=1e-8) for r, p in ref_rows.items()}
for step_i, idx in enumerate(idx_seq):
    gw = torch.randn(idx.numel(), 16) * 0.1
    tbl2.zero_grad()
    (tbl2.gather(idx) * gw).sum().backward()
    tbl2.step(lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip=None)
    # 独立更新命中的参考行
    for r in torch.unique(idx).tolist():
        ref_opts[r].zero_grad()
        mask = (idx == r)
        loss_r = (ref_rows[r].unsqueeze(0) * gw[mask]).sum()
        loss_r.backward()
        ref_opts[r].step()
max_adam_diff = max((tbl2.V[r] - ref_rows[r].detach()).abs().max().item() for r in ref_rows)
check('2b. sparse row-wise Adam == torch.optim.Adam',
      max_adam_diff < 1e-6 and int(tbl2.row_step[7]) == 3 and int(tbl2.row_step[3]) == 2 and int(tbl2.row_step[5]) == 0,
      'max|dV|=%.2e steps=(7:%d,3:%d,5:%d)' % (max_adam_diff, tbl2.row_step[7], tbl2.row_step[3], tbl2.row_step[5]))

# 3. W_o 零初始化与两步全链路梯度连通
pkm_g = ProductKeyMemory(hidden_size=64, n_side=16, d_half=16, d_v=32, k=4, device='cpu', seed=11)
x = torch.randn(2, 8, 64, requires_grad=True)
y0 = pkm_g(x)
check('3a. zero-init W_o => step 0 output == 0', y0.abs().max().item() == 0.0, 'max|y0|=%.2e' % y0.abs().max().item())
opt_g = torch.optim.AdamW(pkm_g.parameters(), lr=1e-2)
(y0 * torch.randn_like(y0)).sum().backward()
wo_g1 = pkm_g.W_o.weight.grad.norm().item()
opt_g.step()
pkm_g.table.step(1e-2)
opt_g.zero_grad()
pkm_g.table.zero_grad()
y1 = pkm_g(torch.randn(2, 8, 64))
(y1 * torch.randn_like(y1)).sum().backward()
grads = {n: p.grad.norm().item() for n, p in pkm_g.named_parameters()}
v_hits = pkm_g.table.step(1e-2)
all_nz = all(v > 0 and torch.isfinite(torch.tensor(v)) for v in grads.values()) and wo_g1 > 0 and v_hits > 0
check('3b. step 1 W_o + step 2 all params & V grad > 0', all_nz,
      'step1 W_o=%.3e | step2 min_g=%.3e | V_hits=%d' % (wo_g1, min(grads.values()), v_hits))

# 4. GDNPKMWrapper：等活跃参数、总参数、init_keys_from_collected、stats、续训状态往返
m = GDNPKMWrapper(layers=(1, 2, 3, 4), n_side=512, d_half=128, d_v=512, k=8, shrink_ffn=1536, init_seed=2024, device='cpu')
check('4a. active_params <= GDN 106.27M & total ~643M',
      m.active_params <= 106_271_232 and 640_000_000 <= m.total_params <= 650_000_000,
      'active=%s | total=%s (%.2fx GM-6)' % (f'{m.active_params:,}', f'{m.total_params:,}', m.total_params / 105_949_310))

# 小型包装器跑完整前向（CPU 上不跑 FLA CUDA kernel，只测小层数或直接测 ProductKeyMemory 集成逻辑）
# 注：GatedDeltaNet 的 FLA triton kernel 只能在 CUDA 跑，所以完整模型前向留到 GPU 冒烟；这里测包装器状态与初始化逻辑
m.collect_queries(True)
with torch.no_grad():
    for m_ in m.mems:
        m_._query(torch.randn(600, 768))
m.init_keys_from_collected(seed=2024)
k1_rms = m.mems[0].k1.pow(2).mean(dim=-1).sqrt()
check('4b. data-dependent key init => unit RMS keys',
      (k1_rms - 1.0).abs().max().item() < 1e-4,
      'rms in [%.5f, %.5f]' % (k1_rms.min().item(), k1_rms.max().item()))

m.start_stats()
with torch.no_grad():
    for m_ in m.mems:
        _ = m_(torch.randn(4, 32, 768))
st_list = m.finish_stats()
check('4c. stats reporting across all 4 layers',
      len(st_list) == 4 and all(s['uniq_rows'] > 0 and s['active_k1'] > 10 for s in st_list),
      'L1 active_k1=%d/512 ent=%.3f uniq=%d/%d' % (
          st_list[0]['active_k1'], st_list[0]['ent_k1'], st_list[0]['uniq_rows'], st_list[0]['total_lookups']))

# 状态往返（用小型表以免 2 GB CPU 拷贝浪费时间）
ms = ProductKeyMemory(hidden_size=64, n_side=16, d_half=16, d_v=32, k=4, device='cpu', seed=5)
ms.table.V.add_(0.33)
ms.table.row_step[5] = 42
saved = ms.table.state()
ms2 = ProductKeyMemory(hidden_size=64, n_side=16, d_half=16, d_v=32, k=4, device='cpu', seed=99)
ms2.table.load_state(saved)
check('4d. table state save/load roundtrip',
      torch.equal(ms.table.V, ms2.table.V) and torch.equal(ms.table.row_step, ms2.table.row_step))

# 5. bf16 SSD 导出 + 异步读取（buffered + O_DIRECT on ext4 /tmp）
with tempfile.TemporaryDirectory(dir='/tmp') as td:
    bin_p = os.path.join(td, 'pkm_test.bin')
    tbl_io = GpuSparseTable(256, 512, init_std=0.05, device='cpu', seed=77)
    tbl_io.export_ssd_bin(bin_p)
    pick = torch.tensor([0, 1, 3, 4, 7, 127, 255], dtype=torch.long)
    ref_bf = tbl_io.V.index_select(0, pick).to(torch.bfloat16)
    for direct in (False, True):
        rd = AsyncSSDPKMReader(bin_p, 256, 512, workers=4, direct=direct)
        try:
            got = rd.finish(rd.prefetch_async(pick), device='cpu')
            got_p = rd.read_parallel(pick, device='cpu')
            check('5. SSD reader (direct=%-5s) == V.bfloat16()' % direct,
                  torch.equal(got, ref_bf) and torch.equal(got_p, ref_bf), 'bytes=%d' % os.path.getsize(bin_p))
        finally:
            rd.close()

# 6. 矩存储精度：bf16 矩 vs fp32 矩——同一串稀疏梯度、400 步逐行 Adam 后，学到的更新量相对偏差；
#    以及跨精度的续训往返（保存 / 加载后下一步逐位相同）
torch.manual_seed(4321)
N_STEPS, ROWS_, DIM_ = 400, 512, 64
_g = torch.Generator().manual_seed(99)
sched = []
for s_ in range(N_STEPS):
    sched.append((torch.randint(0, ROWS_, (96,), generator=_g),
                  torch.randn(96, DIM_, generator=_g) * 0.05 * (0.3 + 0.7 * s_ / N_STEPS)))


def _run_tbl(state_dtype, lo, hi, tbl=None):
    tbl = GpuSparseTable(ROWS_, DIM_, init_std=0.05, device='cpu', seed=7, state_dtype=state_dtype) if tbl is None else tbl
    for idx, grad in sched[lo:hi]:
        tbl.zero_grad()
        (tbl.gather(idx) * grad).sum().backward()
        tbl.step(lr=1e-2)
    return tbl


V0 = GpuSparseTable(ROWS_, DIM_, init_std=0.05, device='cpu', seed=7, state_dtype='fp32').V
t32 = _run_tbl('fp32', 0, N_STEPS)
t16 = _run_tbl('bf16', 0, N_STEPS)
learned32 = t32.V - V0
rel = float((t16.V - t32.V).norm() / learned32.norm())
check('6a. bf16 moments vs fp32 moments (400 steps)', rel <= 0.03 and t16.m.dtype == torch.bfloat16 and t16.V.dtype == torch.float32,
      'rel err of learned updates %.2e' % rel)
half16 = _run_tbl('bf16', 0, 200)
clone = GpuSparseTable(ROWS_, DIM_, init_std=0.05, device='cpu', seed=1, state_dtype='bf16')
clone.load_state(half16.state())
a_ = _run_tbl('bf16', 200, 260, tbl=half16)
b_ = _run_tbl('bf16', 200, 260, tbl=clone)
check('6b. bf16 state roundtrip -> next steps bitwise equal', torch.equal(a_.V, b_.V) and torch.equal(a_.m, b_.m))
half32 = _run_tbl('fp32', 0, 200)
mix = GpuSparseTable(ROWS_, DIM_, init_std=0.05, device='cpu', seed=1, state_dtype='bf16')
mix.load_state(half32.state())
mix = _run_tbl('bf16', 200, N_STEPS, tbl=mix)
rel_mix = float((mix.V - t32.V).norm() / learned32.norm())
check('6c. fp32 -> bf16 resume (200 + 200 steps) vs all-fp32', rel_mix <= 0.03 and mix.m.dtype == torch.bfloat16,
      'rel err %.2e' % rel_mix)

print('SPM UNIT TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
