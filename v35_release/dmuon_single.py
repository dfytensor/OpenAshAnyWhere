# -*- coding: utf-8 -*-
"""dmuon_single.py — DMuon 的单卡封装：矩阵参数走 Muon，其余参数走 AdamW。

为什么不用 dmuon.Muon 本身：它是为多卡"专属参数归属"设计的（必须先 dedicate_params，非专属参数还必须包在
FSDP2 / replicate 里），单卡上这套机制没有收益，却会把参数对象替换掉，与我们的续训存档、召回锚点
（按参数对象引用）悄悄冲突。这里保持参数对象原样，只取它的两样东西：

  1. Newton–Schulz kernel：dmuon.optim.newton_schulz.NewtonSchulz（默认 "gram" 后端：Gram 空间迭代 +
     Polar Express 系数 + 重启；本机 SM89 无可选快速 kernel，走官方的 cuBLAS 通用路径）
  2. 更新规则：与 dmuon/optim/muon.py 的 owner 本地更新逐式一致（即 Moonlight 版 Muon）
         buf = μ·buf + grad；nesterov 时 ns_input = grad + μ·buf
         update = NS(ns_input)；scale = 0.2·sqrt(max(m, n))
         p ← (1 − lr·wd)·p − lr·scale·update        （解耦权重衰减）

AdamW 组的数学与 torch.optim.AdamW 完全相同（foreach 实现；见 test_dmuon_single.py 的逐位对照）。

DMuon 来源：F:\\夸克\\dmuon-main\\dmuon-main（v0.2.0，Apache-2.0，arXiv:2606.27153），包树 sha256 前缀 f7167b6d2d78c0b0；
WSL 里的接入方式见 install_dmuon_wsl.sh。
"""
import math

import torch
from torch.optim import Optimizer


def default_muon_predicate(name, p):
    """DMuon 文档的路由准则：2D 矩阵、足够大（numel ≥ 100k）、不是嵌入 / 码本 / 输出头。"""
    if p.ndim != 2 or p.numel() < 100_000:
        return False
    return not any(k in name for k in ('state_em', 'state_pos_em', 'head_score', 'em.'))


class DMuonSingle(Optimizer):
    """单卡 Muon + AdamW。named_params 为 (name, param) 序列；use_muon(name, param) 为 True 的走 Muon。

    param_groups[0] = Muon 组（键：lr / momentum / weight_decay / kind='muon'）
    param_groups[1] = AdamW 组（键：lr / betas / eps / weight_decay / kind='adamw'）
    两组都带 base_lr，供训练循环按同一条调度曲线分别缩放。
    """

    def __init__(self, named_params, *, use_muon=default_muon_predicate, lr=0.02, momentum=0.95, nesterov=True,
                 weight_decay=0.0, ns_steps=5, ns_backend='gram', ns_graph=True, adamw_lr=3e-4, adamw_betas=(0.9, 0.95),
                 adamw_eps=1e-8, adamw_weight_decay=0.01):
        try:
            from dmuon.optim.newton_schulz import NewtonSchulz       # 懒导入：只有真用 Muon 时才付导入开销
        except ImportError:
            # WSL 本地副本（/root/dmuon_pkg，见 install_dmuon_wsl.sh）丢失时，回退到 F: 盘上的源目录
            import sys
            src = '/mnt/f/夸克/dmuon-main/dmuon-main'
            if src not in sys.path:
                sys.path.insert(0, src)
            from dmuon.optim.newton_schulz import NewtonSchulz
        self._ns = NewtonSchulz(backend=ns_backend)
        muon_params, adamw_params = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            (muon_params if use_muon(name, p) else adamw_params).append(p)
        groups = [
            dict(params=muon_params, lr=lr, base_lr=lr, kind='muon', momentum=momentum, weight_decay=weight_decay),
            dict(params=adamw_params, lr=adamw_lr, base_lr=adamw_lr, kind='adamw', betas=tuple(adamw_betas),
                 eps=adamw_eps, weight_decay=adamw_weight_decay),
        ]
        super().__init__(groups, dict(lr=lr))
        self._ns_steps = int(ns_steps)
        self._nesterov = bool(nesterov)
        # DMuon 自带的按形状 CUDA Graph 回放（dmuon/optim/ns_graph.py）：一次 NS 要发射 25–30 个 kernel，
        #   91 个参数逐步发射是纯发射受限（剖析：128×128 与 2304×768 都是 ~1.4 ms/次；回放 0.07–0.46 ms，
        #   输出逐位相同）。lr / wd / 动量不进 graph，调度变化无需重新捕获；捕获失败会自动退回逐次发射。
        #   环境变量 DMUON_NS_CUDA_GRAPH=0 可关闭（与 DMuon 一致）。
        self._ns_graph = None
        if ns_graph:
            from dmuon.optim.ns_graph import NSGraphCache, enabled as _ns_graph_enabled
            if _ns_graph_enabled():
                self._ns_graph = NSGraphCache()
        self._ns_fn = lambda G: self._ns.local(G, self._ns_steps)

    def set_lr_fraction(self, frac):
        """按调度曲线的比例同时缩放两组学习率（训练循环每步调用）。"""
        for g in self.param_groups:
            g['lr'] = g['base_lr'] * frac

    @staticmethod
    def _muon_update(p, g, state, ns_fn, graph_cache, momentum, nesterov, lr, weight_decay):
        """与 dmuon/optim/muon.py 的 owner 本地更新逐式一致。graph_cache 为 None 时逐次发射。"""
        if 'momentum_buffer' not in state:
            state['momentum_buffer'] = g.to(p.dtype).clone()
        else:
            state['momentum_buffer'].mul_(momentum).add_(g)
        ns_input = g.add(state['momentum_buffer'], alpha=momentum) if nesterov else state['momentum_buffer']
        update = graph_cache.run(ns_fn, ns_input) if graph_cache is not None else ns_fn(ns_input)
        m = p.shape[0]
        n = p.view(m, -1).shape[1]
        scale = 0.2 * (max(m, n) ** 0.5)
        if weight_decay > 0:
            p.mul_(1.0 - lr * weight_decay)
        # update 可能是某个形状的持久输出缓冲（graph 路径）：必须在下一次同形状回放前消费掉，这里立即使用
        p.add_(update.view_as(p).to(device=p.device, dtype=p.dtype), alpha=-lr * scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        muon_g, adamw_g = self.param_groups[0], self.param_groups[1]
        lr, mu, wd = muon_g['lr'], muon_g['momentum'], muon_g['weight_decay']
        for p in muon_g['params']:
            if p.grad is None:
                continue
            self._muon_update(p, p.grad, self.state[p], self._ns_fn, self._ns_graph, mu, self._nesterov, lr, wd)

        # ---- AdamW 组：与 torch.optim.AdamW 的 foreach 数学相同 ----
        ps = [p for p in adamw_g['params'] if p.grad is not None]
        if ps:
            gs = [p.grad for p in ps]
            states = [self.state[p] for p in ps]
            for s, p in zip(states, ps):
                if not s:
                    s['step'] = 0
                    s['exp_avg'] = torch.zeros_like(p)
                    s['exp_avg_sq'] = torch.zeros_like(p)
                s['step'] += 1
            b1, b2 = adamw_g['betas']
            eps, wda, alr = adamw_g['eps'], adamw_g['weight_decay'], adamw_g['lr']
            exp_avgs = [s['exp_avg'] for s in states]
            exp_avg_sqs = [s['exp_avg_sq'] for s in states]
            if wda != 0:
                torch._foreach_mul_(ps, 1.0 - alr * wda)
            torch._foreach_lerp_(exp_avgs, gs, 1.0 - b1)
            torch._foreach_mul_(exp_avg_sqs, b2)
            torch._foreach_addcmul_(exp_avg_sqs, gs, gs, 1.0 - b2)
            steps = [s['step'] for s in states]
            bc1 = [1.0 - b1 ** t for t in steps]
            bc2_sqrt = [math.sqrt(1.0 - b2 ** t) for t in steps]
            denom = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denom, bc2_sqrt)
            torch._foreach_add_(denom, eps)
            torch._foreach_addcdiv_(ps, exp_avgs, denom, [-alr / b for b in bc1])
        return loss
