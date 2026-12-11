# -*- coding: utf-8 -*-
"""test_gdn_mem.py — GM-1 的单元测试（GPU 空闲时约 1 分钟）：
   1) MEM 头那次 FLA 调用的语义：q = 当前键、k = 前移一位的键、v = 当前键、g = 0、β = 1，对朴素递推
      S ← S + k_t ⊗ (v_t − S^T k_t)，o_t = q_t^T S · K^-0.5（与 open_ash_v3 解码路径锚定的是同一条 FLA 语义）
   2) 模型能建、参数 ≤ GDN、五层的 MEM 头共用一张码本（码本在 state_dict 里只出现一次）
   3) 一步训练：MEM 头与码本的梯度有限且非零；W_out 置零时 MEM 旁路对输出的贡献恰为零（它是一条真正的旁路）
    5) （GDNM_VARIANT=gdnm3 才跑）GM-3 的键里身份段恰占一半能量；去掉约束（gdnm2 的键构成）后不再是——带反面对照"""
import os
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch.nn.functional as F                                    # noqa: E402
from fla.ops.gated_delta_rule import chunk_gated_delta_rule        # noqa: E402
import baseline_gdn_mem as G                                       # noqa: E402
from train_ab import build                                         # noqa: E402

DEV = 'cuda'
ok = True
torch.manual_seed(0)
B, S, H, K = 2, 37, 3, 256
k = F.normalize(torch.randn(B, S, H, K, device=DEV, dtype=torch.float64), dim=-1)
k_shift = torch.cat([k[:, :1], k[:, :-1]], dim=1)
# FLA 在 fp64 下不可用：用 fp32 跑 FLA，fp64 跑朴素递推
g = torch.zeros(B, S, H, device=DEV, dtype=torch.float32)
beta = torch.ones(B, S, H, device=DEV, dtype=torch.float32)
o_fla, _ = chunk_gated_delta_rule(q=k.float(), k=k_shift.float(), v=k.float(), g=g, beta=beta,
                                  initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
St = torch.zeros(B, H, K, K, device=DEV, dtype=torch.float64)
o_ref = torch.zeros(B, S, H, K, device=DEV, dtype=torch.float64)
for t in range(S):
    read = torch.einsum('bhkv,bhk->bhv', St, k_shift[:, t].double())          # S^T k_t
    St = St + torch.einsum('bhk,bhv->bhkv', k_shift[:, t].double(), k[:, t].double() - read)   # β = 1
    o_ref[:, t] = torch.einsum('bhkv,bhk->bhv', St, k[:, t].double()) * K ** -0.5
err = ((o_fla.double() - o_ref).norm() / o_ref.norm()).item()
# 反面对照：故意用「不移位」的键写（语义错位一格），误差应当是 O(1)——证明这个测试分得清语义对错
St = torch.zeros(B, H, K, K, device=DEV, dtype=torch.float64)
o_bad = torch.zeros(B, S, H, K, device=DEV, dtype=torch.float64)
for t in range(S):
    read = torch.einsum('bhkv,bhk->bhv', St, k[:, t].double())
    St = St + torch.einsum('bhk,bhv->bhkv', k[:, t].double(), k[:, t].double() - read)
    o_bad[:, t] = torch.einsum('bhkv,bhk->bhv', St, k[:, t].double()) * K ** -0.5
err_bad = ((o_fla.double() - o_bad).norm() / o_bad.norm()).item()
# FLA 的 fp32 路径内部是 TF32 精度（Triton 的 tl.dot），舍入量级约 1e-3；语义错位会是 O(1)
c1 = err < 3e-3 and err_bad > 0.3
ok &= c1
print('1) MEM 头的 FLA 调用对朴素递推（FLA fp32 路径内部是 TF32；递推用 fp64）：相对 L2 %.2e | 反面对照（不移位）%.2e | o 的 std %.3e → %s' % (
    err, err_bad, o_ref.std().item(), 'PASS' if c1 else 'FAIL'))

torch.manual_seed(2024)
V = os.environ.get('GDNM_VARIANT', 'gdnm')              # gdnm = gm（GM-1）；gdnm2 = GM-2（MEM 读出归一化）；gdnm3 = GM-3（键里身份段占一半）
w = build(V)
m = w.model
n = sum(p.numel() for p in m.parameters())
sd_keys = [k_ for k_ in m.state_dict() if 'codebook' in k_]
mem_keys = [k_ for k_ in m.state_dict() if '.attn.mem.' in k_]
exp_mem = 5 * (4 if V == 'gdnm' else 5)                   # 每层的 MEM 张量数：gm 是 4，gm2 / gm3 多一个门 → 5
c2 = n <= G.GDN_PARAMS and len(sd_keys) == 1 and len(mem_keys) == exp_mem
ok &= c2
print('2) %s：参数 %s（GDN 的 %.1f%%）| 码本在 state_dict 里出现 %d 次 | MEM 头的张量 %d 个（5 层 × %d）→ %s' % (
    V, f'{n:,}', n / G.GDN_PARAMS * 100, len(sd_keys), len(mem_keys), exp_mem // 5, 'PASS' if c2 else 'FAIL'))

w = w.to(DEV)
w.train()
ids = torch.randint(1, G.VOC, (4, 129), device=DEV)
with torch.autocast('cuda', dtype=torch.bfloat16):
    loss, _ = w.forward_loss(ids[:, :-1], ids[:, 1:])
loss.backward()
mem_params = [(k_, p) for k_, p in w.named_parameters() if '.attn.mem.' in k_ or 'codebook' in k_]
finite = all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in mem_params)
nonzero = sum(1 for _, p in mem_params if p.grad is not None and p.grad.float().abs().sum() > 0)
c3 = bool(torch.isfinite(loss)) and finite and nonzero >= len(mem_params) - 4      # out_proj 的后 480 行恒为零输入，允许其梯度为零
ok &= c3
print('3) 一步训练：loss %.4f | MEM 头与码本的 %d 个张量梯度全部有限 %s，非零 %d 个 → %s' % (
    loss.item(), len(mem_params), finite, nonzero, 'PASS' if c3 else 'FAIL'))

w.eval()
layers_ = w.model.model.layers
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    a, _ = w(ids[:, :-1])
    for layer in layers_:
        layer.attn.mem.W_out.zero_()
        layer.attn.mem.out_proj.weight.zero_()
    b, _ = w(ids[:, :-1])
    for layer in layers_:
        layer.attn.mem_off = True
    c, _ = w(ids[:, :-1])
d1 = (a.float() - c.float()).abs().max().item()
d2 = (b.float() - c.float()).abs().max().item()
c4 = d1 > 0 and d2 == 0.0
ok &= c4
print('4) MEM 旁路：原样时对 logits 的最大改变 %.3e；W_out 与 out_proj 置零后对「旁路整个关掉」的最大差 %.3e（应恰为 0）→ %s' % (
    d1, d2, 'PASS' if c4 else 'FAIL'))

if V in ('gdnm3', 'gdnm4'):
    # GM-3：键里身份段（前 96 维）的能量占比应恰为 0.5（每一层、每一个头）。直接调 mem.keys，不经 W_out / out_proj（第 4 项已把它们置零）。
    #   反面对照：把约束去掉（identity_share = None，即 gdnm2 的键构成）后占比应当离 0.5 很远——证明这个测试分得清约束有没有生效。
    B_ = ids.shape[0]
    target = layers_[0].attn.mem.identity_share        # gdnm3 是 0.5；gdnm4 是它自己的占比
    x_ = torch.randn(B_, 64, 768, device=DEV)

    def share_of(layer):
        k_ = layer.attn.mem.keys(x_, ids[:, :64])
        return (k_[:, :, :, :96].double().pow(2).sum(-1).mean() / k_.double().pow(2).sum(-1).mean()).item()

    with torch.no_grad():
        shares = [share_of(layer) for layer in layers_]
        for layer in layers_:
            layer.attn.mem.identity_share = None
        shares_ctrl = [share_of(layer) for layer in layers_]
        for layer in layers_:
            layer.attn.mem.identity_share = target
        shares_back = [share_of(layer) for layer in layers_]
    worst = max(abs(s - target) for s in shares)
    c5 = worst < 1e-3 and min(abs(s - target) for s in shares_ctrl) > 0.05 and max(abs(a_ - b_) for a_, b_ in zip(shares, shares_back)) == 0.0
    ok &= c5
    print('5) 键里身份段的能量占比（各层；目标 %.2f）：%s | 离目标最远 %.2e | 反面对照（去掉约束）%s | 恢复后逐位相同 %s → %s' % (
        target, ' '.join('%.5f' % s for s in shares), worst, ' '.join('%.3f' % s for s in shares_ctrl),
        max(abs(a_ - b_) for a_, b_ in zip(shares, shares_back)) == 0.0, 'PASS' if c5 else 'FAIL'))
print('GDN MEM TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
