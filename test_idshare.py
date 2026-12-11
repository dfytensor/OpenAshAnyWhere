# -*- coding: utf-8 -*-
"""test_idshare.py — 构造开关 mem_identity_share（add_idshare.py，arch v53dyi = dy + 身份段占一半能量）的功能检查。
在 dy@80k 的六开关数值路径下跑（run_idshare_tests.sh 设置环境变量）。GPU 空闲时约 1 分钟。
 1) v53dyi 的参数量等于 dy（105,494,237），每层的开关是 0.5；同种子下初始权重与 v53dy 逐位相同
 2) _id_share：MEM 头两段各自归一化后，经联合归一化的键里身份段能量占比 ≈ 0.5；WRITE 头逐位不变；关闭时两个输入原样返回
 3) 融合打包路径对 eager 路径的前向（随机初始化，bf16 autocast）
 4) 解码一致性：prefill + 逐 token 解码 对 整段前向（解码走 eager 分支、整段走融合打包，两条路径必须对得上）
 5) 一步训练：loss 有限；没有梯度的参数只有架构里本就不参与前向的那几个，其余梯度全部有限
"""
import math
import os
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.manual_seed(2024)
GDN_PARAMS = 106_293_052
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
ok = True
m = build('v53dyi').cuda()
torch.manual_seed(2024)                                              # 同一个种子下再建 v53dy：初始权重才可比
m0 = build('v53dy').cuda()
n = sum(p.numel() for p in m.parameters())
a0 = m.decoder_layers[0].self_attention_linear
sd_i, sd_0 = m.state_dict(), m0.state_dict()
same_init = sd_i.keys() == sd_0.keys() and all(torch.equal(sd_i[k], sd_0[k]) for k in sd_i)
share_ok = all(l_.self_attention_linear.mem_identity_share == 0.5 for l_ in m.decoder_layers)
c1 = n == 105494237 and n <= GDN_PARAMS and share_ok and same_init
ok &= c1
print('1) v53dyi：参数 %s（dy 105,494,237；GDN 106,293,052）| 每层开关 %s | 与 v53dy 同种子的初始权重逐位相同 %s → %s' % (
    f'{n:,}', share_ok, same_init, 'PASS' if c1 else 'FAIL'))
del m0, sd_i, sd_0
torch.cuda.empty_cache()

B, S, H, dh, D = 4, 128, a0.heads, a0.d_head, a0.kv_dh
mh = a0.mem_heads
c_tok = torch.randn(B, dh, S, H, device=DEV) * 0.02
kx = torch.randn(B, S, H, D - dh, device=DEV)
c2, kx2 = a0._id_share(c_tok, kx)
key = torch.cat([c2.permute(0, 3, 2, 1), kx2.permute(0, 2, 1, 3)], dim=-1)
key = key / (key.norm(dim=-1, keepdim=True) + 1e-6)                  # 打包核 / eager 路径随后的联合归一化
share = key[..., :dh].pow(2).sum(-1) / key.pow(2).sum(-1)             # (B,H,S)
share_mem = share[:, :mh]
write_same = torch.equal(c2[..., mh:], c_tok[..., mh:]) and torch.equal(kx2[:, :, mh:], kx[:, :, mh:])
a_off = build('v53dy').cuda().decoder_layers[0].self_attention_linear   # 开关为 None 的层：两个输入必须原样返回
off_same = a_off.mem_identity_share is None and a_off._id_share(c_tok, kx)[0] is c_tok and a_off._id_share(c_tok, kx)[1] is kx
c2e = share_mem.min().item() >= 0.49 and share_mem.max().item() <= 0.51 and write_same and off_same
ok &= c2e
print('2) _id_share：联合归一化后 MEM 头键里身份段的能量占比 %.4f – %.4f（应 ≈ 0.5）| WRITE 头逐位不变 %s | 开关为 None 的层原样返回 %s → %s' % (
    share_mem.min().item(), share_mem.max().item(), write_same, off_same, 'PASS' if c2e else 'FAIL'))
del a_off
torch.cuda.empty_cache()

raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
m.eval()


@torch.no_grad()
def step(x_, st=None, pos=0):
    with AC:
        return m(x_, st, pos)


def report(tag, a, b, thr_rel, thr_arg):
    d_rel = (a - b).abs().mean().item() / b.std().item() * 100
    d_arg = (a.argmax(-1) == b.argmax(-1)).float().mean().item() * 100
    print('%s：|Δ| 均值 %.2e（std 的 %.2f%%）最大 %.2e | argmax 一致 %.2f%% → %s' % (
        tag, (a - b).abs().mean().item(), d_rel, (a - b).abs().max().item(), d_arg,
        'PASS' if (d_rel < thr_rel and d_arg > thr_arg) else 'FAIL'))
    return d_rel < thr_rel and d_arg > thr_arg


ids = torch.stack([stream[i:i + 1025] for i in range(20000, 20000 + 4 * 3000, 3000)]).cuda()
fused, _ = step(ids[:, :-1])
O._TRITON_FUSE2, O._FUSE_FLAPACK, O._FUSE3 = False, False, False
eager, _ = step(ids[:, :-1])
O._TRITON_FUSE2, O._FUSE_FLAPACK, O._FUSE3 = True, True, True
ok &= report('3) 融合打包路径对 eager 路径（v53dyi，随机初始化，bf16）', fused.float(), eager.float(), 10.0, 90.0)

P, T = 128, 128
full, _ = step(ids[:, :-1])
_, st = step(ids[:, :P], None, 0)
outs = []
for t in range(T):
    lo, st = step(ids[:, P + t:P + t + 1], st, P + t)
    outs.append(lo)
ok &= report('4) 解码一致性（v53dyi：prefill 128 + 逐 token 128 步，对整段）', full[:, P:P + T].float(), torch.cat(outs, 1).float(), 1.0, 97.0)

m.train()
x, y = ids[:, :256], ids[:, 1:257]
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
with AC:
    loss, _ = m.forward_loss(x, y, fused_ce=True)
loss.backward()
nog = sorted(n_ for n_, p in m.named_parameters() if p.grad is None)
bad_g = [n_ for n_, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
gn = sum(p.grad.float().pow(2).sum().item() for p in m.parameters() if p.grad is not None)
DEAD = ('.alpha', 'kv_gate', 'kv_beta_fla', 'layer_norm.weight', 'layer_norm.bias')
nog_ok = len(nog) == 5 * len(m.decoder_layers) and all(n_.endswith(DEAD) for n_ in nog)
c5 = bool(torch.isfinite(loss)) and math.isfinite(gn) and nog_ok and not bad_g
ok &= c5
print('5) 一步训练（融合 AdamW）：loss %.4f | 梯度平方和 %.6e | 没有梯度的参数 %d 个 | 非有限梯度 %d 个 → %s' % (
    loss.item(), gn, len(nog), len(bad_g), 'PASS' if c5 else 'FAIL'))
print('IDSHARE TEST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
