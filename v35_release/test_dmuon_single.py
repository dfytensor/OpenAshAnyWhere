# -*- coding: utf-8 -*-
"""test_dmuon_single.py — DMuonSingle 的正确性与开销（GPU 空闲时约 2 分钟，含一次 dmuon 导入）
 1) AdamW 组：与 torch.optim.AdamW（同超参）在 20 步随机梯度后逐位对照（max |Δ| 应 ~1e-7 量级）
 2) Muon 组：与独立的参考实现（动量 / Nesterov / dmuon.newton_schulz / 缩放 / 解耦衰减逐步手算）逐位对照
 3) state_dict 存取往返：存档 → 新建优化器 → 载入 → 再走 5 步，应与不中断的优化器逐位相同
 4) 开销：v53dmp 真实梯度（bs 32 × 384 的一步前向反向）下，AdamW.step 与 DMuonSingle.step 的耗时
"""
import copy
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dmuon_single import DMuonSingle, default_muon_predicate

DEV = 'cuda'
torch.manual_seed(0)


def make_named(shapes):
    return [(f'p{i}', torch.nn.Parameter(torch.randn(*s, device=DEV) * 0.02)) for i, s in enumerate(shapes)]


# ---------- 1) AdamW 组对照 ----------
named = make_named([(64, 48), (48,), (32, 16), (16, 64)])
ref = torch.optim.AdamW([copy.deepcopy(p.detach()) for _, p in named], lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
opt = DMuonSingle(named, use_muon=lambda n, p: False, adamw_lr=3e-4, adamw_betas=(0.9, 0.95), adamw_eps=1e-8, adamw_weight_decay=0.01)
assert len(opt.param_groups[0]['params']) == 0 and len(opt.param_groups[1]['params']) == 4
torch.manual_seed(1)
for t in range(20):
    lr = 3e-4 * (0.1 + 0.9 * (t / 20))
    for g in ref.param_groups:
        g['lr'] = lr
    opt.set_lr_fraction(lr / 3e-4)
    for (_, p), rp in zip(named, ref.param_groups[0]['params']):
        g = torch.randn_like(p) * (0.5 + t * 0.1)
        p.grad, rp.grad = g.clone(), g.clone()
    ref.step()
    opt.step()
d = max((p.detach() - rp.detach()).abs().max().item() for (_, p), rp in zip(named, ref.param_groups[0]['params']))
rel = d / max(p.detach().abs().max().item() for _, p in named)
print('1) AdamW group vs torch.optim.AdamW after 20 steps: max |Δ| = %.3e (relative %.1e) -> %s' % (d, rel, 'OK' if rel < 1e-5 else 'MISMATCH'))
assert rel < 1e-5

# ---------- 2) Muon 组对照 ----------
named = make_named([(256, 128), (96, 320)])
opt = DMuonSingle(named, use_muon=lambda n, p: True, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0)
from dmuon.optim.newton_schulz import NewtonSchulz, newton_schulz
ns_ref = NewtonSchulz(backend='gram')
refp = [copy.deepcopy(p.detach()) for _, p in named]
bufs = [None, None]
torch.manual_seed(2)
for t in range(6):
    lr = 0.02 * (t + 1) / 6
    opt.param_groups[0]['lr'] = lr
    grads = [torch.randn_like(p) for _, p in named]
    for (_, p), g in zip(named, grads):
        p.grad = g.clone()
    opt.step()
    for rp, g, i in zip(refp, grads, range(2)):
        bufs[i] = g.clone() if bufs[i] is None else bufs[i].mul_(0.95).add_(g)
        ns_in = g.add(bufs[i], alpha=0.95)
        upd = ns_ref.local(ns_in, 5)
        m, n = rp.shape
        rp.add_(upd.view_as(rp).to(rp.dtype), alpha=-lr * 0.2 * (max(m, n) ** 0.5))
d = max((p.detach() - rp).abs().max().item() for (_, p), rp in zip(named, refp))
print('2) Muon group vs step-by-step reference after 6 steps: max |Δ| = %.3e -> %s' % (d, 'OK' if d < 1e-6 else 'MISMATCH'))
assert d < 1e-6

# ---------- 3) state_dict 往返 ----------
named = make_named([(128, 96), (64,)])
opt = DMuonSingle(named, use_muon=default_muon_predicate, lr=0.02, adamw_lr=3e-4)
torch.manual_seed(3)
grads_seq = [[torch.randn_like(p) for _, p in named] for _ in range(10)]
for gs in grads_seq[:5]:
    for (_, p), g in zip(named, gs):
        p.grad = g.clone()
    opt.step()
sd = copy.deepcopy(opt.state_dict())
p_mid = [copy.deepcopy(p.detach()) for _, p in named]
for gs in grads_seq[5:]:
    for (_, p), g in zip(named, gs):
        p.grad = g.clone()
    opt.step()
p_full = [copy.deepcopy(p.detach()) for _, p in named]
named2 = [(n, torch.nn.Parameter(p_mid[i].clone())) for i, (n, _) in enumerate(named)]
opt2 = DMuonSingle(named2, use_muon=default_muon_predicate, lr=0.02, adamw_lr=3e-4)
opt2.load_state_dict(sd)
for gs in grads_seq[5:]:
    for (_, p), g in zip(named2, gs):
        p.grad = g.clone()
    opt2.step()
d = max((p.detach() - q.detach()).abs().max().item() for (_, p), (_, q) in zip(named, named2))
print('3) state_dict round trip (resume after 5 of 10 steps): max |Δ| = %.3e -> %s' % (d, 'OK' if d == 0.0 else 'DIFFERS'))
assert d == 0.0

# ---------- 4) 开销：v53dmp 的真实梯度 ----------
from fastdata import load_stream
from train_ab import build
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt').cuda()
named = list(m.named_parameters())
muon_n = sum(1 for n, p in named if default_muon_predicate(n, p))
print('4) v53dmp routing: Muon %d params (%s elements) | AdamW %d params' % (
    muon_n, '{:,}'.format(sum(p.numel() for n, p in named if default_muon_predicate(n, p))), len(named) - muon_n))
batch = torch.stack([stream[i:i + 385] for i in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
opt_adamw = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
opt_dmuon = DMuonSingle(named, use_muon=default_muon_predicate, lr=0.02, momentum=0.95, weight_decay=0.0, adamw_lr=3e-4)
print('   DMuon NS path: %s' % ('CUDA-graph per shape (DMuon NSGraphCache)' if opt_dmuon._ns_graph is not None else 'eager (graph disabled)'))


def bench_step(opt, label, iters=10):
    for _ in range(3):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(batch[:, :-1], batch[:, 1:], fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(batch[:, :-1], batch[:, 1:], fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters * 1e3
    # 只量优化器一步
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        opt.step()
    torch.cuda.synchronize()
    do = (time.time() - t0) / iters * 1e3
    print('   %-10s full train step %.1f ms | optimizer.step alone %.1f ms' % (label, dt, do))
    return dt


ta = bench_step(opt_adamw, 'AdamW')
td = bench_step(opt_dmuon, 'DMuon')
print('   optimizer overhead: %+.1f ms/step (%+.1f%%)' % (td - ta, (td / ta - 1) * 100))

# ---------- 5) CUDA Graph 回放路径对逐次发射：逐位相同（含两个同形状参数——持久输出缓冲被依次复用的情形）----------
named_e = make_named([(2304, 768), (384, 768), (384, 768), (96, 320)])
named_g = [(n, torch.nn.Parameter(p.detach().clone())) for n, p in named_e]
opt_e = DMuonSingle(named_e, use_muon=lambda n, p: True, lr=0.02, ns_graph=False)
opt_g = DMuonSingle(named_g, use_muon=lambda n, p: True, lr=0.02, ns_graph=True)
assert opt_g._ns_graph is not None
torch.manual_seed(4)
for t in range(6):            # 第 1 次逐次发射（预热），第 2 次捕获，之后回放
    ge = [torch.randn_like(p) for _, p in named_e]
    for opt, named in ((opt_e, named_e), (opt_g, named_g)):
        opt.param_groups[0]['lr'] = 0.02 * (t + 1) / 6
        for (_, p), g in zip(named, ge):
            p.grad = g.clone()
        opt.step()
d = max((p.detach() - q.detach()).abs().max().item() for (_, p), (_, q) in zip(named_e, named_g))
caps = sum(1 for sg in opt_g._ns_graph._graphs.values() if sg.graph is not None)
dead = sum(1 for sg in opt_g._ns_graph._graphs.values() if sg.dead)
print('5) CUDA-graph path vs eager over 6 steps (3 shapes, two params share one shape): max |Δ| = %.3e | captured %d/3, dead %d -> %s'
      % (d, caps, dead, 'OK' if d == 0.0 and caps == 3 else 'FAIL'))
assert d == 0.0 and caps == 3
print('DMUON SINGLE TEST DONE')
