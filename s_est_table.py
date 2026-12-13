# -*- coding: utf-8 -*-
"""s_est_table.py — OpenASH-SSD 阶段一核心模块：超大规模参数化多尺度静态记忆表（S-EST，Static Exact-Slot Table）。

设计目标：
  1) 显存恒定极小：表权重（50M / 200M / 1B / 4B+ 参数）常驻主机 RAM（训练期）或 NVMe SSD（推理期），
     GPU 显存里只放当前 batch 命中的极少数行（~10–20 MB），与表总规模无关。
  2) 零延迟异步预取：哈希地址只依赖当前及历史 input_ids（2-gram + 3-gram，各 K=2 个独立哈希），
     在第 0 层开算之前即可全部确定，推理期可由后台线程提前从 NVMe 预取并被前几层计算完全掩盖。
  3) 精确稀疏更新（训练期）：仅对本步命中的唯一行做 CPU 向量化 Sparse AdamW，不扫描整张十亿级大表。
  4) 因果性与零初始化：哈希严格因果（仅用 ids[<=t]）；与主干的上下文门控融合默认零初始化输出投影，
     第 0 步与基础骨干逐位相同。
"""
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F


def sest_hashes(ids, num_rows):
    """严格因果多尺度哈希：2-gram × 2 哈希 + 3-gram × 2 哈希 → (B, T, 4) int64 ∈ [0, num_rows)。
    只使用 ids[<= t]（序列起点左侧用 -1 补齐，偏移 +1 后非负，绝不溢出 int64）。"""
    B, T = ids.shape
    dev = ids.device
    neg1 = torch.full((B, 1), -1, dtype=torch.long, device=dev)
    p1 = torch.cat([neg1, ids[:, :-1]], 1)
    p2 = torch.cat([neg1, p1[:, :-1]], 1)
    a0, a1, a2 = ids + 1, p1 + 1, p2 + 1
    # 4 组互质大奇数混合（2 个 2-gram + 2 个 3-gram）
    h2a = (a1 * 2654435761 + a0 * 40503 + 17) % num_rows
    h2b = (a1 * 2246822519 + a0 * 3266489917 + 97) % num_rows
    h3a = (a2 * 2654435761 + a1 * 40503 + a0 * 2246822519 + 31) % num_rows
    h3b = (a2 * 3266489917 + a1 * 668265263 + a0 * 374761393 + 131) % num_rows
    return torch.stack([h2a, h2b, h3a, h3b], dim=-1)


class _OffloadGatherFn(torch.autograd.Function):
    """自定义 autograd 桥：前向从 CPU 权重表按唯一行收集到目标设备（GPU/CPU），反向把梯度归约回唯一行送给 CPU 稀疏队列。"""

    @staticmethod
    def forward(ctx, _anchor, flat_idx, table_ref):
        # flat_idx: (N,) int64 on compute device
        dev = flat_idx.device
        idx_cpu = flat_idx.detach().to('cpu', non_blocking=False)
        uniq, inv = torch.unique(idx_cpu, return_inverse=True)
        # 仅收集唯一行再搬到计算设备（去重减少 2x-4x PCIe 流量与 CPU 拷贝）
        rows = table_ref.weight.index_select(0, uniq)
        if dev.type == 'cuda':
            rows_dev = rows.to(dev, non_blocking=True)
            inv_dev = inv.to(dev, non_blocking=True)
        else:
            rows_dev, inv_dev = rows, inv
        out = rows_dev.index_select(0, inv_dev)
        ctx.uniq_cpu = uniq
        ctx.inv_dev = inv_dev
        ctx.table_ref = table_ref
        ctx.num_uniq = uniq.numel()
        return out

    @staticmethod
    def backward(ctx, grad_out):
        # 在计算设备（GPU）上先把重复索引的梯度按 uniq 聚合，再把极小的 (U, D) 搬回 CPU
        U = ctx.num_uniq
        D = grad_out.shape[-1]
        g_uniq = torch.zeros((U, D), dtype=torch.float32, device=grad_out.device)
        g_uniq.index_add_(0, ctx.inv_dev, grad_out.float())
        ctx.table_ref._pending_grads.append((ctx.uniq_cpu, g_uniq.to('cpu')))
        return None, None, None


class OffloadSparseTable:
    """主机 RAM 常驻的超大稀疏参数表 + 精确向量化 Sparse AdamW（不注册为 GPU nn.Parameter，零 GPU 常驻显存）。

    存储开销（bf16 权重 + bf16 一二阶矩 + int32 步数，每行 dim=128）：
      每参数仅 6 字节（比 fp32 AdamW 的 16 字节省 2.7×）：
        - 50M 参数 ≈ 0.30 GB RAM
        - 200M 参数 ≈ 1.20 GB RAM
        - 1B 参数 ≈ 6.00 GB RAM（本机 42.8 GB 可用内存轻松放下 4B+！）
    也支持 float32 精度模式（用于精确数值微分单元测试）。"""

    def __init__(self, num_rows: int, row_dim: int = 128, init_std: float = 0.02,
                 storage_dtype=torch.bfloat16, seed: int = 2024):
        self.num_rows = int(num_rows)
        self.row_dim = int(row_dim)
        self.storage_dtype = storage_dtype
        g = torch.Generator(device='cpu').manual_seed(seed)
        # 分块初始化避免 1B 表一次性分配双倍 fp32 临时内存
        self.weight = torch.empty((self.num_rows, self.row_dim), dtype=storage_dtype, device='cpu')
        blk = 262144
        for s in range(0, self.num_rows, blk):
            e = min(s + blk, self.num_rows)
            self.weight[s:e].copy_(torch.randn((e - s, self.row_dim), generator=g, dtype=torch.float32).mul_(init_std).to(storage_dtype))
        self.exp_avg = torch.zeros((self.num_rows, self.row_dim), dtype=storage_dtype, device='cpu')
        self.exp_avg_sq = torch.zeros((self.num_rows, self.row_dim), dtype=storage_dtype, device='cpu')
        self.row_step = torch.zeros((self.num_rows,), dtype=torch.int32, device='cpu')
        self._pending_grads = []
        self._grad_anchor = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    @property
    def num_params(self):
        return self.num_rows * self.row_dim

    @property
    def ram_bytes(self):
        return (self.weight.numel() * self.weight.element_size()
                + self.exp_avg.numel() * self.exp_avg.element_size()
                + self.exp_avg_sq.numel() * self.exp_avg_sq.element_size()
                + self.row_step.numel() * self.row_step.element_size())

    def gather(self, flat_idx):
        return _OffloadGatherFn.apply(self._grad_anchor, flat_idx, self)

    def zero_grad(self):
        self._pending_grads.clear()

    @torch.no_grad()
    def step(self, lr: float, beta1: float = 0.9, beta2: float = 0.95, eps: float = 1e-8,
             weight_decay: float = 0.01, grad_clip: float = 1.0):
        """仅更新本步命中的唯一行（带逐行独立 bias-correction 步数，语义等价标准 AdamW）。"""
        if not self._pending_grads:
            return 0
        if len(self._pending_grads) == 1:
            uniq, g = self._pending_grads[0]
        else:
            all_u = torch.cat([u for u, _ in self._pending_grads])
            all_g = torch.cat([gg for _, gg in self._pending_grads], dim=0)
            uniq, inv = torch.unique(all_u, return_inverse=True)
            g = torch.zeros((uniq.numel(), self.row_dim), dtype=torch.float32)
            g.index_add_(0, inv, all_g)
        self._pending_grads.clear()
        if grad_clip is not None and grad_clip > 0:
            gn = g.norm().item()
            if gn > grad_clip:
                g.mul_(grad_clip / (gn + 1e-12))

        w = self.weight.index_select(0, uniq).float()
        m = self.exp_avg.index_select(0, uniq).float()
        v = self.exp_avg_sq.index_select(0, uniq).float()
        st = self.row_step.index_select(0, uniq) + 1

        # Decoupled weight decay (AdamW)
        if weight_decay > 0:
            w.mul_(1.0 - lr * weight_decay)
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        st_f = st.float().unsqueeze(-1)
        bc1 = 1.0 - beta1 ** st_f
        bc2 = 1.0 - beta2 ** st_f
        denom = (v / bc2).sqrt_().add_(eps)
        w.addcdiv_(m / bc1, denom, value=-lr)

        self.weight.index_copy_(0, uniq, w.to(self.storage_dtype))
        self.exp_avg.index_copy_(0, uniq, m.to(self.storage_dtype))
        self.exp_avg_sq.index_copy_(0, uniq, v.to(self.storage_dtype))
        self.row_step.index_copy_(0, uniq, st)
        return int(uniq.numel())

    def export_ssd_bin(self, path: str):
        """把表权重导出为裸二进制文件（fp16 / bf16，推理期供 SSD 异步预取器直接按偏移读取）。"""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'wb') as f:
            blk = 262144
            for s in range(0, self.num_rows, blk):
                e = min(s + blk, self.num_rows)
                f.write(self.weight[s:e].contiguous().view(torch.uint8).numpy().tobytes())


class AsyncSSDSESTReader:
    """真实 NVMe SSD 异步预取读取器：按行偏移 pread，支持在 Layer 0 开算前提交异步预取任务。"""

    def __init__(self, bin_path: str, num_rows: int, row_dim: int = 128, dtype=torch.bfloat16, workers: int = 4):
        self.bin_path = bin_path
        self.num_rows = int(num_rows)
        self.row_dim = int(row_dim)
        self.dtype = dtype
        self.elem_bytes = torch.empty((), dtype=dtype).element_size()
        self.row_bytes = self.row_dim * self.elem_bytes
        self.fd = os.open(bin_path, os.O_RDONLY)
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def _read_rows(self, indices_list):
        buf = bytearray(len(indices_list) * self.row_bytes)
        mv = memoryview(buf)
        rb = self.row_bytes
        fd = self.fd
        for i, ridx in enumerate(indices_list):
            data = os.pread(fd, rb, int(ridx) * rb)
            mv[i * rb:(i + 1) * rb] = data
        return torch.frombuffer(buf, dtype=torch.uint8).view(self.dtype).view(len(indices_list), self.row_dim).clone()

    def prefetch_async(self, flat_idx_cpu):
        uniq, inv = torch.unique(flat_idx_cpu, return_inverse=True)
        fut = self.pool.submit(self._read_rows, uniq.tolist())
        return fut, inv

    def finish(self, handle, device='cuda'):
        fut, inv = handle
        rows = fut.result()
        if str(device).startswith('cuda'):
            rows = rows.to(device, non_blocking=True)
            inv = inv.to(device, non_blocking=True)
        return rows.index_select(0, inv)

    def close(self):
        self.pool.shutdown(wait=True)
        os.close(self.fd)


class SESTFusionBlock(nn.Module):
    """GPU 常驻的上下文门控融合块（挂在骨干早期层，例如 Layer 1 之后）。
    接收多尺度 S-EST 检索结果 e_mem (B, T, 2 * row_dim)：
      - 前半 row_dim = 2-gram 两哈希均值，后半 row_dim = 3-gram 两哈希均值
      - k_m = W_k(RMSNorm(e_mem)), v_m = W_v(RMSNorm(e_mem))  (W_v 零初始化 → 第 0 步与基座逐位相同)
      - gate = sigmoid( (RMSNorm(h) · RMSNorm(k_m)) / sqrt(D) )
      - 输出 h + gate * v_m
    """

    def __init__(self, hidden_size: int = 768, row_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.row_dim = int(row_dim)
        self.mem_dim = 2 * self.row_dim
        self.W_k = nn.Linear(self.mem_dim, hidden_size, bias=False)
        self.W_v = nn.Linear(self.mem_dim, hidden_size, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        self.init_fusion()

    def init_fusion(self):
        nn.init.normal_(self.W_k.weight, mean=0.0, std=self.mem_dim ** -0.5)
        nn.init.zeros_(self.W_v.weight)

    @staticmethod
    def _rms(x):
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()

    def forward(self, h, rows_4):
        """h: (B, T, D); rows_4: (B, T, 4, row_dim) -> (B, T, D)."""
        e2 = 0.5 * (rows_4[:, :, 0, :] + rows_4[:, :, 1, :])
        e3 = 0.5 * (rows_4[:, :, 2, :] + rows_4[:, :, 3, :])
        e_mem = torch.cat([self._rms(e2.float()), self._rms(e3.float())], dim=-1)
        if self.drop is not None and self.training:
            e_mem = self.drop(e_mem)
        e_in = e_mem.to(self.W_k.weight.dtype)
        k_m = self.W_k(e_in).float()
        v_m = self.W_v(e_in).float()
        gate = torch.sigmoid((self._rms(h.float()) * self._rms(k_m)).sum(dim=-1, keepdim=True) * (self.hidden_size ** -0.5))
        return h + (gate * v_m).to(h.dtype)
