# -*- coding: utf-8 -*-
"""smoke_lean.py — v53dx（精简版：dmn 去掉 ① 衰减最大值通道与 aux 读出，主干换成 GDN 的形状，省下的参数给 FFN；LEAN-1）冒烟
（GPU 空闲时约 1 分钟；环境变量与训练链相同）
1) 参数量等于登记值且 ≤ GDN 106,293,052；精简开关确实生效（无 combined / decay / head_linear / aux 读出；层数与键宽如登记）
2) 解码一致性：prefill + 逐 token 解码 对 整段前向（随机初始化，bf16 autocast；同 debug_lean_decode.py 的口径——
   两条路径必须在同一种精度下比；第一版把 prefill / 解码漏在 autocast 外面，报出 96.97%，是脚本的错）
3) 续块一致性：1024 token 分 4 块携带状态前向 对 一次性前向（随机初始化；① 的状态槽位换成了占位，验证状态传递没坏）
4) 融合路径（TF2 + 融合打包 + MoE 快路径）对 eager 路径的前向（随机初始化）
5) 一步训练：loss 有限；没有梯度的参数只有架构里本就不参与前向的那几个，其余梯度全部有限
"""
import math
import os
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

# 默认 = dx（LEAN-1）；LEAN-2 的链用环境变量换成 dy：LEAN_ARCH=v53dy LEAN_EXPECTED_PARAMS=105494237 LEAN_EXPECTED_EM=full
ARCH = os.environ.get('LEAN_ARCH', 'v53dx')
EXPECTED_PARAMS = int(os.environ.get('LEAN_EXPECTED_PARAMS', '105673949'))   # params_lean.py / timing_lean2.out（2026-12-08 00:20）
EXPECTED_LAYERS, EXPECTED_KV = 5, 256
EM_KIND = os.environ.get('LEAN_EXPECTED_EM', 'factorized')                  # factorized（秩 192）| full（768 维）
EXPECTED_MEM = int(os.environ.get('LEAN_EXPECTED_MEM', '3'))                  # MEM 永久头数（dy / dyi 是 3；dy4 传 4）
GDN_PARAMS = 106_293_052
DEV = 'cuda'
torch.manual_seed(2024)
m = build(ARCH)
m.cuda()
n = sum(p.numel() for p in m.parameters())
ok = True
a0 = m.decoder_layers[0].self_attention_linear
em_full = type(m.em).__name__ == 'Embedding'
em_ok = em_full == (EM_KIND == 'full')
lean_ok = (getattr(a0, 'lean', False) and a0.combined is None and a0.decay_v is None and a0.decay_b is None
           and a0.head_linear is None and a0.o_read is None and a0.o_mix is None and not a0.use_decay and a0.pure_read
           and a0.state_em is not None and a0.kv_shift and a0.dm_state and a0.mem_heads == EXPECTED_MEM and a0.heads == 8)
c1 = (n == EXPECTED_PARAMS and n <= GDN_PARAMS and lean_ok and em_ok and len(m.decoder_layers) == EXPECTED_LAYERS
      and a0.kv_dh == EXPECTED_KV and m.pos_em is None)
ok &= c1
print('1) %s：参数 %s（登记值 %s；GDN 106,293,052）| %d 层 | 键宽 %d | 精简开关 %s | MEM 头 %d（登记值 %d）| 词嵌入 %s → %s' % (
    ARCH, f'{n:,}', f'{EXPECTED_PARAMS:,}', len(m.decoder_layers), a0.kv_dh, lean_ok, a0.mem_heads, EXPECTED_MEM,
    '满秩 %d 维' % m.em.embedding_dim if em_full else '因子化秩 %d' % m.em.E.embedding_dim, 'PASS' if c1 else 'FAIL'))

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
AC = torch.autocast('cuda', dtype=torch.bfloat16)
m.eval()


@torch.no_grad()
def step(x, st=None, pos=0):
    with AC:
        return m(x, st, pos)


def report(tag, a, b, thr_rel, thr_arg):
    d_rel = (a - b).abs().mean().item() / b.std().item() * 100
    d_arg = (a.argmax(-1) == b.argmax(-1)).float().mean().item() * 100
    dis = ((a.argmax(-1) != b.argmax(-1)).float().mean(0)[:8]).tolist()
    print('%s：|Δ| 均值 %.2e（std 的 %.2f%%）最大 %.2e | argmax 一致 %.2f%% | 解码前 8 步的逐步不一致率 %s → %s' % (
        tag, (a - b).abs().mean().item(), d_rel, (a - b).abs().max().item(), d_arg, ' '.join('%.3f' % v for v in dis),
        'PASS' if (d_rel < thr_rel and d_arg > thr_arg) else 'FAIL'))
    return d_rel < thr_rel and d_arg > thr_arg


ids = torch.stack([stream[i:i + 257] for i in range(1000, 1000 + 8 * 503, 503)]).cuda()
P, T = 128, 128
full, _ = step(ids[:, :-1])
_, st = step(ids[:, :P], None, 0)
outs = []
for t in range(T):
    lo, st = step(ids[:, P + t:P + t + 1], st, P + t)
    outs.append(lo)
c2 = report('2) 解码一致性（随机初始化，bf16）：prefill 128 + 逐 token 128 步 对 整段',
            full[:, P:P + T].float(), torch.cat(outs, 1).float(), 1.0, 97.0)
ok &= c2

ids2 = torch.stack([stream[i:i + 1025] for i in range(20000, 20000 + 4 * 3000, 3000)]).cuda()
full2, _ = step(ids2[:, :-1])
st2, pieces, pos = None, [], 0
for lo in range(0, 1024, 256):
    lo_g, st2 = step(ids2[:, lo:lo + 256], st2, pos)
    pieces.append(lo_g)
    pos += 256
c3 = report('3) 续块一致性（随机初始化，bf16）：1024 分 4 块 对 一次性',
            full2.float(), torch.cat(pieces, 1).float(), 1.0, 97.0)
ok &= c3

fused, _ = step(ids2[:, :-1])
O._TRITON_FUSE2, O._FUSE_FLAPACK, O._FUSE3 = False, False, False
eager, _ = step(ids2[:, :-1])
O._TRITON_FUSE2, O._FUSE_FLAPACK, O._FUSE3 = True, True, True
c4 = report('4) 融合路径对 eager（随机初始化，bf16）', fused.float(), eager.float(), 10.0, 90.0)
ok &= c4

m.train()
x, y = ids2[:, :256], ids2[:, 1:257]
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
with AC:
    loss, _ = m.forward_loss(x, y, fused_ce=True)
loss.backward()
nog = sorted(n_ for n_, p in m.named_parameters() if p.grad is None)
bad = [n_ for n_, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
gn = sum(p.grad.float().pow(2).sum().item() for p in m.parameters() if p.grad is not None)
torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
opt.step()
DEAD = ('.alpha', 'kv_gate', 'kv_beta_fla', 'layer_norm.weight', 'layer_norm.bias')   # 架构里本就不参与前向的旧参数（dmn 的 35 个 = 7 层 × 这 5 个）
nog_ok = len(nog) == 5 * len(m.decoder_layers) and all(n_.endswith(DEAD) for n_ in nog)
c5 = bool(torch.isfinite(loss)) and math.isfinite(gn) and nog_ok and not bad
ok &= c5
print('5) 一步训练（融合 AdamW）：loss %.4f | 梯度平方和 %.6e | 没有梯度的参数 %d 个（%s）| 非有限梯度 %d 个 → %s' % (
    loss.item(), gn, len(nog), ' '.join(sorted({n_.split('.')[-1] for n_ in nog})), len(bad), 'PASS' if c5 else 'FAIL'))

for _ in range(3):
    opt.zero_grad(set_to_none=True)
    with AC:
        loss, _ = m.forward_loss(ids2[:, :384], ids2[:, 1:385], fused_ce=True)
    loss.backward()
    opt.step()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    opt.zero_grad(set_to_none=True)
    with AC:
        loss, _ = m.forward_loss(ids2[:, :384], ids2[:, 1:385], fused_ce=True)
    loss.backward()
    opt.step()
torch.cuda.synchronize()
print('   （批 4×384 的 10 步计时 %.1f ms/步，含裁剪与优化器；只作冒烟参考）' % ((time.time() - t0) / 10 * 1e3))
print('LEAN SMOKE %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
