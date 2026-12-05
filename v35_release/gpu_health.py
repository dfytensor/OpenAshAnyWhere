# -*- coding: utf-8 -*-
"""gpu_health.py — GPU 体检：基础计算 / CUDA Graph 捕获与回放 / DMuon 的 NS Graph 缓存 / FLA 的 chunk_gated_delta_rule
   （定位 "CUDA driver error: device not ready" 出在哪一类操作；每一步单独 try，失败的继续往下测）
环境变量：NSGRAPH=0 时 DMuon 用逐次发射（DMUON_NS_CUDA_GRAPH=0）。"""
import os
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
DEV = 'cuda'


def step(name, fn):
    t0 = time.time()
    try:
        r = fn()
        torch.cuda.synchronize()
        print('%-44s OK   (%.2fs) %s' % (name, time.time() - t0, r if r is not None else ''), flush=True)
        return True
    except Exception as e:
        torch.cuda.synchronize() if False else None
        print('%-44s FAIL (%.2fs) %s: %s' % (name, time.time() - t0, type(e).__name__, str(e)[:160]), flush=True)
        return False


x = torch.randn(2048, 2048, device=DEV)
step('basic matmul', lambda: '%.1f' % (x @ x).sum().item())
step('allocator: 1 GB empty + free', lambda: torch.empty(268435456, device=DEV).sum().item())


def graph_replay():
    a = torch.randn(1024, 1024, device=DEV)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            b = a @ a
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        c = (a @ a) * 2.0
    for _ in range(5):
        g.replay()
    return 'out %.4f' % (c.sum().item())


step('CUDA graph capture + replay (matmul)', graph_replay)

import dmuon  # noqa: E402
from dmuon.optim.newton_schulz import NewtonSchulz  # noqa: E402
ns = NewtonSchulz(backend='gram')
G = torch.randn(768, 768, device=DEV)
step('DMuon NS eager (gram)', lambda: 'sv ok' if torch.isfinite(ns.local(G, 5)).all().item() else 'nan')
from dmuon.optim.ns_graph import NSGraphCache  # noqa: E402
cache = NSGraphCache()
ns_fn = lambda T: ns.local(T, 5)  # noqa: E731
outs = [cache.run(ns_fn, G) for _ in range(6)]        # 第 1 次逐次、第 2 次捕获、之后回放
key = ((768, 768), G.dtype, G.device.index)
step('DMuon NSGraphCache (capture + 4 replays)', lambda: 'captured, replays OK' if cache._graphs[key].graph is not None and not cache._graphs[key].dead else 'NOT captured (dead=%s)' % cache._graphs[key].dead)

from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: E402
B, T, H, K, V = 32, 384, 8, 240, 240
q = torch.randn(B, T, H, K, device=DEV); k = torch.randn(B, T, H, K, device=DEV); v = torch.randn(B, T, H, V, device=DEV)
g = torch.zeros(B, T, H, device=DEV); beta = torch.ones(B, T, H, device=DEV)


def fla_fwd():
    o, s = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=False)
    return 'o %s finite %s' % (tuple(o.shape), torch.isfinite(o).all().item())


step('FLA chunk_gated_delta_rule fwd (32x384x8x240)', fla_fwd)

# 完整模型的一步（DMuon，graph 开或关）
from dmuon_single import DMuonSingle, default_muon_predicate  # noqa: E402
from fastdata import load_stream  # noqa: E402
from train_ab import build  # noqa: E402
torch.manual_seed(2024)
m = build('v53dmp').to(DEV)
use_graph = os.environ.get('NSGRAPH', '1') != '0'
opt = DMuonSingle(list(m.named_parameters()), use_muon=default_muon_predicate, lr=0.02, ns_graph=use_graph, adamw_lr=3e-4)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt')
batch = torch.stack([stream[i:i + 385] for i in range(2000, 2000 + 32 * 450, 450)]).to(DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)


def train_steps(n):
    for i in range(n):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(batch[:, :-1], batch[:, 1:], fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return 'loss %.4f (graph=%s)' % (loss.item(), use_graph)


step('model step x3 (DMuon, NS graph=%s)' % use_graph, lambda: train_steps(3))
step('model step x3 again', lambda: train_steps(3))
print('mem: max allocated %.2f GB | reserved %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9))
print('GPU HEALTH DONE')
