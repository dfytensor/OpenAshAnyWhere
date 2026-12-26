# -*- coding: utf-8 -*-
"""spm.py — 乘积键记忆层（Product-Key Memory，等活跃参数 / 等 FLOPs）：SSD 常驻容量的第二种设计。

来源：
  - Lample et al. 2019「Large Memory Layers with Product Keys」：乘积键分解索引（n_side × n_side = M 个键）+ 查询样本初始化子键；
  - Berges et al. 2025「Memory Layers at Scale」：输入硅门控 silu(W_g h) ⊙ Σ softmax(s) V_i，替换若干层部分 FFN 以保持等活跃参数 / 等 FLOPs。
  - 与 S-EST（s_est_table.py，无标签 n-gram 哈希表）的区别：查询来自隐藏态、键可学习、无哈希碰撞叠加。
  - 与 CM-MoE v1–v3 的区别：token 级细粒度 top-k 检索 + 查询与子键双侧 RMS 归一（从数学上堵死「靠拉大个别键范数引发塌缩」的路径）。

等活跃参数配置（默认）：
  - 在 GM-6 的 Layer 1..4 挂 4 个 PKM（每层 n_side=512 → 262,144 行，d_half=128，d_v=512，k=8），
    同时将这 4 层原有 FFN 宽度 2016 调为 1536（shrink_ffn=1536）。
  - 活跃参数：105.99M（与纯 GM-6 105.95M 差 0.03%，严格 ≤ GDN 106.27M）；活跃 FLOPs 持平（差 <0.1%）。
  - 总参数：642.86M（含 536.87M 稀疏值表参数，为 GM-6 总参数的 6.07 倍）。

训练与推理：
  - 训练期：值表 V 与逐行稀疏 Adam 状态常驻 GPU（4 层 fp32 共 6.44 GB）；反向不物化稠密梯度，只更新被命中的唯一行（逐行偏差校正）。
  - 推理期：V 以 bf16 裸文件放 SSD（4 层 1.07 GB；更大表如 4.29B 参数 8.59 GB 亦只读 k 行/token），AsyncSSDPKMReader 4 KB 对齐异步预取。
"""
import json
import math
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F


class GpuSparseTable:
    """常驻 GPU（或 CPU）的稀疏更新值表 + 精确的逐行 Adam（只更新被取到的行；逐行步数做偏差校正）。

    state_dtype：一阶 / 二阶矩的存储精度。'fp32'（默认）每个值参数占 12 GB/十亿；'bf16' 占 8 GB/十亿，
    用于把更大的表装进显存。V 始终保持 fp32（微小更新必须精确累加）；矩在参与计算时升回 fp32，写回时才降精度。
    """

    def __init__(self, num_rows, row_dim, init_std=0.02, device='cuda', seed=2024, state_dtype='fp32'):
        g = torch.Generator(device='cpu').manual_seed(seed)
        self.state_dtype = torch.bfloat16 if str(state_dtype) == 'bf16' else torch.float32
        self.V = (torch.randn(num_rows, row_dim, generator=g) * init_std).to(device)
        self.m = torch.zeros(num_rows, row_dim, dtype=self.state_dtype, device=device)
        self.v = torch.zeros(num_rows, row_dim, dtype=self.state_dtype, device=device)
        self.row_step = torch.zeros(num_rows, dtype=torch.int32, device=device)
        self._pending = []
        self._anchor = torch.zeros(1, device=device, requires_grad=True)

    @property
    def num_params(self):
        return self.V.numel()

    @property
    def device(self):
        return self.V.device

    def to(self, device):
        dev = torch.device(device)
        if self.V.device != dev:
            self.V = self.V.to(dev)
            self.m = self.m.to(dev)
            self.v = self.v.to(dev)
            self.row_step = self.row_step.to(dev)
            self._anchor = torch.zeros(1, device=dev, requires_grad=True)
            self._pending = []
        return self

    def gather(self, idx):
        return _SparseGather.apply(self._anchor, self, idx.reshape(-1))

    def zero_grad(self):
        self._pending = []

    @torch.no_grad()
    def step(self, lr, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip=1.0):
        if not self._pending:
            return 0
        idx = torch.cat([i for i, _ in self._pending])
        g_all = torch.cat([g for _, g in self._pending], dim=0).float()
        self._pending = []
        u, inv = torch.unique(idx, return_inverse=True)
        g = torch.zeros(u.numel(), self.V.shape[1], device=self.V.device, dtype=torch.float32)
        g.index_add_(0, inv, g_all)
        if grad_clip:
            n_ = g.norm(dim=1, keepdim=True)
            g = torch.where(n_ > grad_clip, g * (grad_clip / n_.clamp(min=1e-12)), g)
        t = (self.row_step.index_select(0, u) + 1).float().unsqueeze(1)
        m = self.m.index_select(0, u).float().mul_(beta1).add_(g, alpha=1.0 - beta1)
        v = self.v.index_select(0, u).float().mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        upd = (m / (1.0 - beta1 ** t)) / ((v / (1.0 - beta2 ** t)).sqrt_().add_(eps))
        self.V.index_add_(0, u, upd, alpha=-lr)
        self.m.index_copy_(0, u, m.to(self.state_dtype))
        self.v.index_copy_(0, u, v.to(self.state_dtype))
        self.row_step.index_add_(0, u, torch.ones_like(u, dtype=torch.int32))
        return int(u.numel())

    def state(self):
        return {'V': self.V.detach().cpu(), 'm': self.m.detach().cpu(), 'v': self.v.detach().cpu(),
                'row_step': self.row_step.detach().cpu()}

    def load_state(self, st):
        with torch.no_grad():
            self.V.copy_(st['V'].to(device=self.V.device, dtype=self.V.dtype))
            self.m.copy_(st['m'].to(device=self.V.device, dtype=self.m.dtype))
            self.v.copy_(st['v'].to(device=self.V.device, dtype=self.v.dtype))
            self.row_step.copy_(st['row_step'].to(device=self.V.device, dtype=self.row_step.dtype))

    def export_ssd_bin(self, path):
        """bf16 裸文件，每行 row_dim × 2 字节，连续存放（供推理期按页异步预取）。"""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            for s in range(0, self.V.shape[0], 65536):
                f.write(self.V[s:s + 65536].to('cpu', dtype=torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def _make_table(num_rows, row_dim, device='cuda', seed=2024, state_dtype='fp32', table_kind='gpu', table_path=None, overwrite=False):
    """值表后端：'gpu'（原实现，默认）/ 'host_moments'（spm_host.HostMomentTable：矩在主机锁页内存）/ 'host'（匿名主机内存 +
    硬盘快照）/ 'file'（内存映射文件 + 硬盘快照）。接口相同，见 spm_host.py。"""
    if table_kind == 'gpu':
        return GpuSparseTable(num_rows, row_dim, device=device, seed=seed, state_dtype=state_dtype)
    from spm_host import FileBackedTable, HostMomentTable
    if table_kind == 'host_moments':
        return HostMomentTable(num_rows, row_dim, device=device, seed=seed, state_dtype=state_dtype)
    assert table_kind in ('host', 'file'), 'unknown table_kind %r' % (table_kind,)
    assert table_kind == 'host' or table_path, "table_kind='file' needs table_path"
    return FileBackedTable(num_rows, row_dim, path=table_path, device=device, seed=seed, state_dtype=state_dtype, overwrite=overwrite)


class _SparseGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, _anchor, table, idx):
        ctx.table = table
        ctx.idx = idx
        return table.V.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad_out):
        ctx.table._pending.append((ctx.idx, grad_out))
        return None, None, None


def _rms(x, eps=1e-6):
    return x * x.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return (_rms(x.float(), self.eps) * self.weight.float()).to(x.dtype)


class ProductKeyMemory(nn.Module):
    """Berges et al. (2025) 门控乘积键记忆层 + 严格因果去圆锥防塌缩：
      hn = RMSNorm(h)
      q = W_q(hn) → 用步后 EMA 维护的常量统计量 (q_mean, q_var) 做严格因果中心化标准化（零同序列未来泄露，消除深层各向异性圆锥）
      查询与子键双侧 RMS 归一 → 余弦相似度 s1, s2（× exp(log_scale)）
      Aux-Loss-Free 子键偏置均衡：用 (s1 + bias_k1, s2 + bias_k2) 精确乘积键选 top-k 索引，
      而 softmax 权重 w 使用无偏真实相似度 s1[r1] + s2[r2]（零梯度污染、100% 严格因果）
      y = W_o(silu(W_g(hn)) ⊙ Σ p_j V[row_j])，W_o 零初始化（第 0 步恒等）。
    """

    def __init__(self, hidden_size=768, n_side=512, d_half=128, d_v=512, k=8, device='cuda', seed=2024, state_dtype='fp32',
                 table_kind='gpu', table_path=None, table_overwrite=False):
        super().__init__()
        self.n_side, self.d_half, self.d_v, self.k = int(n_side), int(d_half), int(d_v), int(k)
        self.norm = RMSNorm(hidden_size)
        self.W_q = nn.Linear(hidden_size, 2 * self.d_half, bias=True)
        nn.init.normal_(self.W_q.weight, mean=0.0, std=hidden_size ** -0.5)
        nn.init.zeros_(self.W_q.bias)
        self.k1 = nn.Parameter(torch.empty(self.n_side, self.d_half))
        self.k2 = nn.Parameter(torch.empty(self.n_side, self.d_half))
        nn.init.normal_(self.k1, std=self.d_half ** -0.5)              # 占位初值；正式训练前由 init_keys_from 覆写
        nn.init.normal_(self.k2, std=self.d_half ** -0.5)
        self.log_scale = nn.Parameter(torch.zeros(2))                  # exp(0)=1.0，恒正可学习温度
        # 严格因果延迟统计量（前向只读常量 buffer，步后更新）+ Aux-Loss-Free 子键偏置
        self.register_buffer('q_mean', torch.zeros(2, self.d_half))
        self.register_buffer('q_var', torch.ones(2, self.d_half))
        self.register_buffer('bias_k1', torch.zeros(self.n_side))
        self.register_buffer('bias_k2', torch.zeros(self.n_side))
        self.W_g = nn.Linear(hidden_size, self.d_v, bias=False)
        nn.init.normal_(self.W_g.weight, mean=0.0, std=hidden_size ** -0.5)
        self.W_o = nn.Linear(self.d_v, hidden_size, bias=False)
        nn.init.zeros_(self.W_o.weight)
        self.table = _make_table(self.n_side * self.n_side, self.d_v, device=device, seed=seed, state_dtype=state_dtype,
                                 table_kind=table_kind, table_path=table_path, overwrite=table_overwrite)
        self._qbuf = None
        self._stat_buf = None                                          # 打开时收集评估期利用率统计
        self._last_batch_stat = None                                   # 训练前向暂存本批统计，步后更新 buffer

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters()) + self.table.num_params

    def _query(self, hn):
        q = self.W_q(hn).float().view(-1, 2, self.d_half)
        if self._qbuf is not None:
            self._qbuf.append(q.detach())
        return q

    def _whiten_q(self, q):
        """严格因果查询中心化：只用冻结的步后 EMA buffer (q_mean, q_var)，不看同批/同序列其他位置。"""
        return (q - self.q_mean.float().unsqueeze(0)) * self.q_var.float().add(1e-5).rsqrt().unsqueeze(0)

    @torch.no_grad()
    def init_keys_from(self, samples, gen=None):
        """数据相关初始化：用真实查询样本设置初始 (q_mean, q_var)，中心化后抽 n_side 个作 k1 / k2 初值。"""
        assert samples.shape[0] >= self.n_side
        sf = samples.float()
        mu = sf.mean(dim=0)
        var = sf.var(dim=0, unbiased=False).clamp(min=1e-4)
        self.q_mean.copy_(mu.to(device=self.q_mean.device, dtype=self.q_mean.dtype))
        self.q_var.copy_(var.to(device=self.q_var.device, dtype=self.q_var.dtype))
        self.bias_k1.zero_()
        self.bias_k2.zero_()
        sw = (sf - mu.unsqueeze(0)) * var.add(1e-5).rsqrt().unsqueeze(0)
        pick = torch.randperm(sw.shape[0], generator=gen, device=sw.device)[:self.n_side]
        self.k1.copy_(_rms(sw[pick, 0]).to(device=self.k1.device, dtype=self.k1.dtype))
        self.k2.copy_(_rms(sw[pick, 1]).to(device=self.k2.device, dtype=self.k2.dtype))

    @torch.no_grad()
    def update_aux_state(self, ema=0.05, bias_lr=0.015, bias_clamp=2.0):
        """步后更新：1) 用本批查询均值/方差平滑更新因果 (q_mean, q_var)；2) Aux-Loss-Free 更新零均值子键偏置。"""
        st = self._last_batch_stat
        self._last_batch_stat = None
        if st is None:
            return
        self.q_mean.mul_(1.0 - ema).add_(st['q_mean'].to(self.q_mean.dtype), alpha=ema)
        self.q_var.mul_(1.0 - ema).add_(st['q_var'].clamp(min=1e-4).to(self.q_var.dtype), alpha=ema)
        target = 1.0 / float(self.n_side)
        if bias_lr > 0.0:
            self.bias_k1.add_((target - st['f1']).sign() * bias_lr)
            self.bias_k1.sub_(self.bias_k1.mean()).clamp_(-bias_clamp, bias_clamp)
            self.bias_k2.add_((target - st['f2']).sign() * bias_lr)
            self.bias_k2.sub_(self.bias_k2.mean()).clamp_(-bias_clamp, bias_clamp)

    def lookup(self, hn):
        N = hn.shape[0]
        q_raw = self._query(hn)
        q = self._whiten_q(q_raw)
        sc = torch.exp(self.log_scale.float().clamp(-4.0, 4.0))
        q1 = _rms(q[:, 0]) * (sc[0] * (self.d_half ** -0.5))
        q2 = _rms(q[:, 1]) * (sc[1] * (self.d_half ** -0.5))
        k1 = _rms(self.k1.float())
        k2 = _rms(self.k2.float())
        s1 = q1 @ k1.t()                                               # 无偏相似度（保留梯度与真实排序）
        s2 = q2 @ k2.t()
        # 带偏置选 top-k（DeepSeek-V3 Aux-Loss-Free）；在选出的 (r1, r2) 上取无偏分数算 softmax 权重
        s1_sel = s1 + self.bias_k1.float().unsqueeze(0)
        s2_sel = s2 + self.bias_k2.float().unsqueeze(0)
        v1_sel, i1 = s1_sel.topk(self.k, dim=-1)
        v2_sel, i2 = s2_sel.topk(self.k, dim=-1)
        tot_sel = (v1_sel[:, :, None] + v2_sel[:, None, :]).reshape(N, self.k * self.k)
        _, a = tot_sel.topk(self.k, dim=-1)
        r1 = i1.gather(1, a // self.k)
        r2 = i2.gather(1, a % self.k)
        rows = r1 * self.n_side + r2                                   # (N, k)
        w = s1.gather(1, r1) + s2.gather(1, r2)                        # 无偏真实分数（完全可微至 q, k, log_scale）
        p = torch.softmax(w, dim=-1)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                c1 = torch.bincount(r1.reshape(-1), minlength=self.n_side).float()
                c2 = torch.bincount(r2.reshape(-1), minlength=self.n_side).float()
                self._last_batch_stat = {
                    'q_mean': q_raw.detach().mean(dim=0),
                    'q_var': q_raw.detach().var(dim=0, unbiased=False),
                    'f1': c1 / c1.sum().clamp(min=1.0),
                    'f2': c2 / c2.sum().clamp(min=1.0),
                }
        if self._stat_buf is not None:
            self._stat_buf['r1'].append(r1.detach().cpu())
            self._stat_buf['r2'].append(r2.detach().cpu())
            self._stat_buf['rows'].append(rows.detach().cpu())
        return rows, p

    def forward(self, h):
        b = h.shape[:-1]
        h_flat = h.reshape(-1, h.shape[-1])
        hn = self.norm(h_flat)
        rows, p = self.lookup(hn)
        val = self.table.gather(rows).view(rows.shape[0], self.k, self.d_v)
        agg = (p[..., None] * val).sum(dim=1)
        gated = agg * F.silu(self.W_g(hn).float())
        out = self.W_o(gated.to(h.dtype))
        if self._stat_buf is not None:
            self._stat_buf['out_rms'].append(float(out.detach().float().pow(2).mean().sqrt().item()))
            self._stat_buf['h_rms'].append(float(h_flat.detach().float().pow(2).mean().sqrt().item()))
        return out.view(*b, h.shape[-1])


class _LayerWithPKM(nn.Module):
    def __init__(self, block, mem):
        super().__init__()
        self.block, self.mem = block, mem
        self.mem_off = False

    def forward(self, hidden_states, *args, **kwargs):
        out = self.block(hidden_states, *args, **kwargs)
        if self.mem_off:
            return out
        h = out[0] + self.mem(out[0])
        return (h,) + out[1:]


class GDNPKMWrapper(nn.Module):
    """GM-6 主干 + Layer 1..4 门控乘积键记忆层（默认同步缩这 4 层 FFN 2016→1536 以保持等活跃参数与等 FLOPs）。
    与 FlaMemWrapper / GDNSESTWrapper / GDNCMMoEV3Wrapper 相同接口：
      forward_loss(ids, targets) -> (loss, None)；forward(x) -> (logits, None)。
    """

    def __init__(self, layers=(1, 2, 3, 4), n_side=512, d_half=128, d_v=512, k=8,
                 shrink_ffn=1536, init_seed=2024, device='cuda', opt_dtype='fp32', num_layers=5, table_kind='gpu', table_dir=None,
                 table_fresh=False):
        super().__init__()
        from baseline_gdn_mem import build_gdn_ptr
        from cm_moe_v2 import _shrink_layer_mlp_to
        torch.manual_seed(init_seed)
        if int(num_layers) == 5:
            self.model = build_gdn_ptr()                # 默认路径：与此前所有 5 层实验逐位相同
        else:
            # 骨干缩放实验：直接构造（与 train_dense_ctrl.DenseCtrl 的同种子构造逐位相同，保证与稠密参照臂的初始化配对）
            from baseline_gdn_mem import GatedDeltaNetPtrForCausalLM, GatedDeltaNetConfig, VOC
            cfg_ = GatedDeltaNetConfig(vocab_size=VOC, hidden_size=768, num_hidden_layers=int(num_layers), intermediate_size=2016)
            self.model = GatedDeltaNetPtrForCausalLM(cfg_, est_slots=16384, gate_hidden=32)
        self.cfg = {'layers': list(layers), 'n_side': int(n_side), 'd_half': int(d_half),
                    'd_v': int(d_v), 'k': int(k), 'shrink_ffn': int(shrink_ffn), 'opt_dtype': str(opt_dtype),
                    'num_layers': int(num_layers), 'table_kind': str(table_kind), 'table_dir': (table_dir or '')}
        self.mems = []
        self.wraps = []
        self._snap_slot = None                                  # 快照式表：上一份续训档引用的快照槽
        if table_kind in ('host', 'file'):
            assert table_dir, "table_kind %r needs table_dir (snapshots go there; use the WSL ext4 disk)" % (table_kind,)
            os.makedirs(table_dir, exist_ok=True)
        blocks = self.model.model.layers
        for n_, li in enumerate(layers):
            if shrink_ffn > 0:
                _shrink_layer_mlp_to(blocks[li], shrink_ffn, init_seed + 5003 + n_)
            with torch.random.fork_rng():
                torch.manual_seed(init_seed + 6007 + n_)
                mem = ProductKeyMemory(768, n_side, d_half, d_v, k, device=device, seed=init_seed + 7001 + n_,
                                       state_dtype=opt_dtype, table_kind=table_kind,
                                       table_path=(os.path.join(table_dir, 'pkm_L%d_live.tbl' % li) if table_kind == 'file' else None),
                                       table_overwrite=table_fresh)
            w = _LayerWithPKM(blocks[li], mem)
            blocks[li] = w
            self.mems.append(mem)
            self.wraps.append(w)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        dev = next(self.parameters()).device
        for m_ in self.mems:
            m_.table.to(dev)
        return self

    @property
    def active_params(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def total_params(self):
        return self.active_params + sum(m_.table.num_params for m_ in self.mems)

    def set_mem_off(self, off: bool):
        for w in self.wraps:
            w.mem_off = bool(off)

    def collect_queries(self, on: bool):
        for m_ in self.mems:
            m_._qbuf = [] if on else None

    @torch.no_grad()
    def init_keys_from_collected(self, seed=2024):
        gen = torch.Generator(device='cpu').manual_seed(seed)
        for m_ in self.mems:
            s = torch.cat(m_._qbuf).to('cpu')
            m_.init_keys_from(s, gen=gen)
        self.collect_queries(False)

    def start_stats(self):
        for m_ in self.mems:
            m_._stat_buf = {'r1': [], 'r2': [], 'rows': [], 'out_rms': [], 'h_rms': []}

    def finish_stats(self):
        """返回各层利用率诊断：子键活跃数与归一化熵、唯一命中行数、最高频行占比、温度、支路输出 RMS 占比。"""
        out = []
        for li, m_ in zip(self.cfg['layers'], self.mems):
            buf = m_._stat_buf
            m_._stat_buf = None
            if not buf or not buf['rows']:
                continue
            r1 = torch.cat(buf['r1']).reshape(-1)
            r2 = torch.cat(buf['r2']).reshape(-1)
            rows = torch.cat(buf['rows']).reshape(-1)
            ns = m_.n_side
            c1 = torch.bincount(r1, minlength=ns).float()
            c2 = torch.bincount(r2, minlength=ns).float()
            p1 = c1 / c1.sum().clamp(min=1)
            p2 = c2 / c2.sum().clamp(min=1)
            e1 = float(-(p1 * (p1.clamp(min=1e-12)).log()).sum().item() / math.log(ns))
            e2 = float(-(p2 * (p2.clamp(min=1e-12)).log()).sum().item() / math.log(ns))
            _, rcnt = torch.unique(rows, return_counts=True)
            sc = torch.exp(m_.log_scale.detach().float().clamp(-4.0, 4.0)).cpu().tolist()
            ratio = (sum(buf['out_rms']) / max(1e-12, sum(buf['h_rms'])))
            out.append({
                'layer': li,
                'active_k1': int((c1 > 0).sum().item()),
                'active_k2': int((c2 > 0).sum().item()),
                'ent_k1': round(e1, 3),
                'ent_k2': round(e2, 3),
                'uniq_rows': int(rcnt.numel()),
                'total_lookups': int(rows.numel()),
                'max_row_share': round(float(rcnt.max().item()) / max(1, int(rows.numel())), 4),
                'scale': [round(sc[0], 3), round(sc[1], 3)],
                'out_h_rms': round(ratio, 4),
                'wo_norm': round(float(m_.W_o.weight.detach().float().norm().item()), 3),
            })
        return out

    def spm_zero_grad(self):
        for m_ in self.mems:
            m_.table.zero_grad()

    def spm_step(self, lr, update_aux=True, ema=0.05, bias_lr=0.015):
        n_hits = sum(m_.table.step(lr) for m_ in self.mems)
        if update_aux:
            for m_ in self.mems:
                m_.update_aux_state(ema=ema, bias_lr=bias_lr)
        else:
            for m_ in self.mems:
                m_._last_batch_stat = None
        return n_hits

    def forward_loss(self, ids, targets, fused_ce=True, **_):
        labels = torch.cat([targets[:, -1:], targets[:, :-1]], dim=1)
        out = self.model(input_ids=ids, labels=labels, mem_ids=ids)
        return out.loss, None

    @torch.no_grad()
    def forward(self, x, state=None, pos_offset=0):
        return self.model(input_ids=x, mem_ids=x).logits, None

    def extra_state(self):
        """续训档里的表状态。GPU / 主机矩表返回张量。快照式表（host / file）返回快照元数据：先把活表写进空闲的快照槽
        （带 SHA-256），正被上一份续训档引用的槽不动。"""
        out = {}
        for n_, m_ in enumerate(self.mems):
            t = m_.table
            if getattr(m_.table, 'persist', '') == 'snapshot':
                other = 'sb' if self._snap_slot == 'sa' else 'sa'
                out[str(n_)] = t.snapshot(os.path.join(self.cfg['table_dir'], 'pkm_L%d_%s.tbl' % (self.cfg['layers'][n_], other)))
            else:
                out[str(n_)] = t.state()
        if self.mems and getattr(m_.table, 'persist', '') == 'snapshot':
            self._snap_slot = other
        return out

    def load_extra_state(self, st):
        for n_, m_ in enumerate(self.mems):
            m_.table.load_state(st[str(n_)])            # 快照式表：load_state → restore_from，把快照恢复成新的活表
        if self.mems and getattr(m_.table, 'persist', '') == 'snapshot':
            self._snap_slot = 'sa' if os.path.basename(st['0']['file']).endswith('_sa.tbl') else 'sb'

    def export_final_tables(self, out_dir):
        """训练结束时：把每个快照式表写成 final 快照，并把元数据（路径 + SHA-256）写到 out_dir/pkm_tables_final.json，
        供 eval_bpb.py 加载终态（活表在进程结束后就不在了）。"""
        metas = {}
        for n_, m_ in enumerate(self.mems):
            t = m_.table
            if getattr(m_.table, 'persist', '') == 'snapshot':
                metas[str(n_)] = t.snapshot(os.path.join(self.cfg['table_dir'], 'pkm_L%d_final.tbl' % self.cfg['layers'][n_]))
        if metas:
            p = os.path.join(out_dir, 'pkm_tables_final.json')
            json.dump(metas, open(p + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            os.replace(p + '.tmp', p)
        return metas

    def export_ssd_bins(self, out_dir, tag='final'):
        paths = []
        for li, m_ in zip(self.cfg['layers'], self.mems):
            p = os.path.join(out_dir, 'pkm_%s_L%d.bin' % (tag, li))
            m_.table.export_ssd_bin(p)
            paths.append(p)
        return paths


class AsyncSSDPKMReader:
    """推理期异步预取读取器：从 bf16 裸文件按行号读取 (M_rows, row_dim)。
    direct=True 时使用 O_DIRECT（每线程复用页对齐 mmap 缓冲，消除热循环 mmap/munmap 开销）；
    读多行时可由线程池并发提交 preadv，吃满 NVMe 队列深度。
    """

    def __init__(self, bin_path, num_rows, row_dim, workers=4, direct=False):
        self.bin_path, self.num_rows, self.row_dim = bin_path, int(num_rows), int(row_dim)
        self.row_bytes = self.row_dim * 2
        self.direct = bool(direct)
        flags = os.O_RDONLY | (getattr(os, 'O_DIRECT', 0) if self.direct else 0)
        self.fd = os.open(bin_path, flags)
        self.file_size = os.fstat(self.fd).st_size
        self._buf_pages = ((self.row_bytes + 4095) // 4096 + 1) * 4096
        self._tls = threading.local()
        self._mmaps = []
        self._lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def _get_tls_mmap(self):
        mm = getattr(self._tls, 'mm', None)
        if mm is None:
            mm = mmap.mmap(-1, self._buf_pages)
            self._tls.mm = mm
            with self._lock:
                self._mmaps.append(mm)
        return mm

    def _read_one_direct(self, row):
        off = int(row) * self.row_bytes
        pg_start = (off // 4096) * 4096
        pg_end = ((off + self.row_bytes + 4095) // 4096) * 4096
        nbytes = pg_end - pg_start
        mm = self._get_tls_mmap()
        view = memoryview(mm)[:nbytes]
        try:
            n = os.preadv(self.fd, [view], pg_start)
            in_off = off - pg_start
            if n < in_off + self.row_bytes:
                raise IOError('short O_DIRECT read at row %d (%d < %d)' % (row, n, in_off + self.row_bytes))
            return bytes(view[in_off:in_off + self.row_bytes])
        finally:
            view.release()

    def _read(self, rows):
        buf = bytearray(len(rows) * self.row_bytes)
        mv = memoryview(buf)
        rb = self.row_bytes
        if self.direct:
            for n_, r in enumerate(rows):
                mv[n_ * rb:(n_ + 1) * rb] = self._read_one_direct(r)
        else:
            for n_, r in enumerate(rows):
                mv[n_ * rb:(n_ + 1) * rb] = os.pread(self.fd, rb, int(r) * rb)
        return torch.frombuffer(buf, dtype=torch.uint8).view(torch.bfloat16).view(len(rows), self.row_dim).clone()

    def prefetch_async(self, rows):
        return self.pool.submit(self._read, rows.reshape(-1).tolist())

    def read_parallel(self, rows, device='cuda'):
        """单 token 多行并发读（每行独立提交到线程池，利用 NVMe 队列深度降低延迟）。"""
        row_list = rows.reshape(-1).tolist()
        rb = self.row_bytes
        buf = bytearray(len(row_list) * rb)
        mv = memoryview(buf)
        if self.direct:
            futs = [self.pool.submit(self._read_one_direct, r) for r in row_list]
        else:
            futs = [self.pool.submit(os.pread, self.fd, rb, int(r) * rb) for r in row_list]
        for n_, f in enumerate(futs):
            mv[n_ * rb:(n_ + 1) * rb] = f.result()
        t = torch.frombuffer(buf, dtype=torch.uint8).view(torch.bfloat16).view(len(row_list), self.row_dim).clone()
        return t.to(device)

    def finish(self, fut, device='cuda'):
        return fut.result().to(device)

    def close(self):
        self.pool.shutdown(wait=True)
        for mm in self._mmaps:
            mm.close()
        self._mmaps.clear()
        os.close(self.fd)
