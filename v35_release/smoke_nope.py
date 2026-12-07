# -*- coding: utf-8 -*-
"""smoke_nope.py — v53dmn（dmk 去掉输入端位置嵌入，NOPE-1）冒烟（GPU 空闲时约 1 分钟；环境变量与训练链相同）
1) 参数量 103,624,284（= dmk 105,197,148 − 1,572,864）；pos_em 为 None；no_pos 生效
2) 初始化配对：除 pos_em 外，全部参数的初值与 dmk 逐位相同
3) 同权重下，dmn 的前向 = dmk 在推理时去掉位置嵌入的前向（开关确实只做这一件事）
4) 解码一致性：prefill + 逐 token 解码 对 整段前向（随机初始化）
5) 一步训练：loss 有限、全部参数都有有限梯度
"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402

DEV = 'cuda'
torch.manual_seed(2024)
mk = build('v53dmk')
torch.manual_seed(2024)
mn = build('v53dmn')
mk.cuda()
mn.cuda()
n_mk = sum(p.numel() for p in mk.parameters())
n_mn = sum(p.numel() for p in mn.parameters())
ok = True
print('1) dmk %d | dmn %d（差 %d；pos_em 是 %s；no_pos=%s；max_seq_len=%d）' % (
    n_mk, n_mn, n_mk - n_mn, mn.pos_em, mn.no_pos, mn.max_seq_len))
c1 = (n_mn == 103624284 and mn.pos_em is None and mn.no_pos and n_mk - n_mn == 1572864)
ok &= c1
print('   %s' % ('PASS' if c1 else 'FAIL'))

smk = dict(mk.state_dict())
smn = dict(mn.state_dict())
same = [k for k in smn if k in smk and torch.equal(smn[k], smk[k])]
diff = [k for k in smn if k in smk and not torch.equal(smn[k], smk[k])]
only_mk = [k for k in smk if k not in smn]
c2 = len(diff) == 0 and only_mk == ['pos_em.weight']
ok &= c2
print('2) 初始化：%d 个张量与 dmk 逐位相同，%d 个不同；只在 dmk 里的：%s → %s' % (len(same), len(diff), only_mk, 'PASS' if c2 else 'FAIL'))

mn.load_state_dict({k: v for k, v in smk.items() if k != 'pos_em.weight'}, strict=True)
raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
ids = torch.stack([stream[i:i + 257] for i in range(1000, 1000 + 8 * 503, 503)]).cuda()
mk.no_pos = True
mk.eval()
mn.eval()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
with torch.no_grad(), AC:
    o_n, _ = mn(ids[:, :-1])
    o_k, _ = mk(ids[:, :-1])
c3 = torch.equal(o_n, o_k)
ok &= c3
print('3) 同权重、dmk 推理时去掉位置嵌入：logits 最大差 %.3e → %s' % ((o_n.float() - o_k.float()).abs().max().item(), 'PASS（逐位相同）' if c3 else 'DIFFERS'))


@torch.no_grad()
def consistency(m, P=128, T=128):
    with AC:
        full, _ = m(ids[:, :-1])
        _, st = m(ids[:, :P], None, 0)
        outs = []
        for t in range(T):
            lo, st = m(ids[:, P + t:P + t + 1], st, P + t)
            outs.append(lo)
    dec = torch.cat(outs, 1)
    a, b = full[:, P:P + T].float(), dec.float()
    return (a - b).abs().mean().item(), (a - b).abs().mean().item() / b.std().item() * 100, (a.argmax(-1) == b.argmax(-1)).float().mean().item() * 100


d_abs, d_rel, d_arg = consistency(mn)
c4 = d_rel < 5.0 and d_arg > 97.0
ok &= c4
print('4) 解码一致性（随机初始化）：prefill 128 + 逐 token 128 步 对 整段：|Δ| 均值 %.4f（std 的 %.2f%%）argmax 一致 %.2f%% → %s' % (
    d_abs, d_rel, d_arg, 'PASS' if c4 else 'FAIL'))

mn.train()
mk.train()
opt = torch.optim.AdamW(mn.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
fused = sys.argv[1] == 'fused' if len(sys.argv) > 1 else False
if fused:
    opt = torch.optim.AdamW(mn.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
x, y = ids[:, :256], ids[:, 1:257]
with AC:
    loss, _ = mn.forward_loss(x, y, fused_ce=True)
    loss_k, _ = mk.forward_loss(x, y, fused_ce=True)
loss.backward()
loss_k.backward()
nog = sorted(n for n, p in mn.named_parameters() if p.grad is None)
nog_k = sorted(n for n, p in mk.named_parameters() if p.grad is None and n != 'pos_em.weight')   # mk 里那张表被旁路了
bad = [n for n, p in mn.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
gn = sum(p.grad.float().pow(2).sum().item() for p in mn.parameters() if p.grad is not None)
gn_k = sum(p.grad.float().pow(2).sum().item() for p in mk.parameters() if p.grad is not None)
torch.nn.utils.clip_grad_norm_(mn.parameters(), 1.0)
opt.step()
c5 = bool(torch.isfinite(loss)) and nog == nog_k and not bad
ok &= c5
print('5) 一步训练（%s AdamW）：loss %.4f（dmk 同权重 %.4f）| 没有梯度的参数 %d 个，与 dmk 的集合%s（架构里本就不参与前向的旧参数）'
      ' | 梯度平方和 dmn %.6e 对 dmk %.6e | 非有限梯度 %d 个 → %s' % (
          '融合' if fused else '普通', loss.item(), loss_k.item(), len(nog), '相同' if nog == nog_k else '不同', gn, gn_k, len(bad),
          'PASS' if c5 else 'FAIL'))
print('NOPE SMOKE %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
