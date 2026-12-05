# -*- coding: utf-8 -*-
"""probe_grad_determinism.py — 位置码本梯度不确定性的来源定位（GPU 空闲时约 2 分钟）
   同一个批、同一组权重，反复做 前向+反向，逐位比较各参数的梯度：
     A. 纯 AdamW 训练循环里重复 6 次：哪些参数的梯度出现过不一致？
     B. 同上，但每步之间插入 DMuon(NS graph) 的 step（含一次捕获 + 回放）：不一致的集合是否变化？
     C. 单独测三个反向算子各 8 次：state_pos_emb 查表的反向、state_pos_proj 的权重梯度、state_emb 的反向
"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream
from train_ab import build

DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt')
batch = torch.stack([stream[i:i + 385] for i in range(2000, 2000 + 32 * 450, 450)]).to(DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
X, Y = batch[:, :-1], batch[:, 1:]
params = list(m.named_parameters())
for _, p in params:
    p.grad = torch.zeros_like(p)          # 固定的 .grad 缓冲（set_to_none=False 语义）


def one_bw():
    for _, p in params:
        p.grad.zero_()
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    return {n: p.grad.detach().clone() for n, p in params}


def compare(ref, cur):
    return [n for n, g in ref.items() if not torch.equal(g, cur[n])]


print('=== A. 纯训练循环（AdamW），同一批重复 6 次：梯度出现不一致的参数 ===')
opt = torch.optim.AdamW(m.parameters(), lr=0.0)      # lr=0：不动权重，只看梯度
first = one_bw()
bad = set()
for _ in range(5):
    bad |= set(compare(first, one_bw()))
print('  A 不一致参数: %d %s' % (len(bad), sorted(bad)[:6]))

print('=== B. 每步之间做 DMuon（NS graph：第 2 次捕获，之后回放）的 step ===')
from dmuon_single import DMuonSingle, default_muon_predicate
opt2 = DMuonSingle(params, use_muon=default_muon_predicate, lr=0.0, adamw_lr=0.0)     # 学习率 0：不动权重
first = one_bw()
bad2 = set()
for i in range(5):
    opt2.step()                                       # 捕获 / 回放发生在这里
    bad2 |= set(compare(first, one_bw()))
print('  B 不一致参数: %d %s' % (len(bad2), sorted(bad2)[:6]))
print('  B - A: %s' % sorted(bad2 - bad)[:6])

print('=== C. 单独测三个反向算子（各 8 次）===')
att = m.decoder_layers[0].self_attention_linear
x = torch.randn(32, 384, 768, device=DEV)


def rep(label, fn, n=8):
    outs = [fn() for _ in range(n)]
    nd = sum(1 for o in outs[1:] if not torch.equal(o, outs[0]))
    print('  %-44s %d/%d 次与第 1 次不同' % (label, nd, n))


with torch.no_grad():
    pass
idx = torch.arange(0, 384, device=DEV).clamp(max=383).expand(32, 384)
E = att.state_pos_em.weight


def emb_bwd():
    with torch.enable_grad():
        with AC:
            out = torch.nn.functional.embedding(idx, E)
            g = torch.autograd.grad((out.float() * torch.arange(out.shape[-1], device=DEV) * 1e-3).sum(), E)[0]
    return g


rep('state_pos_em 查表反向（nn.Embedding 默认）', emb_bwd)
Es = att.state_em.weight
tok = X.view(-1)


def emb_bwd_tok():
    with torch.enable_grad():
        with AC:
            out = torch.nn.functional.embedding(tok[:12288], Es)
            g = torch.autograd.grad((out.float() * torch.arange(out.shape[-1], device=DEV) * 1e-3).sum(), Es)[0]
    return g


rep('state_em 查表反向（nn.Embedding 默认，同规模索引）', emb_bwd_tok)
W = att.state_pos_proj.weight


def lin_wgrad():
    with torch.enable_grad():
        with AC:
            out = torch.nn.functional.linear(E[idx].view(12288, 64), W)
            g = torch.autograd.grad((out.float() * torch.arange(out.shape[-1], device=DEV) * 1e-3).sum(), W)[0]
    return g


rep('state_pos_proj 的权重梯度（autocast bf16 线性）', lin_wgrad)
print('PROBE GRAD DETERMINISM DONE')
