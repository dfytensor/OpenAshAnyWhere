# -*- coding: utf-8 -*-
"""gdn_sest.py — OpenASH-SSD 阶段一模型：固定 106M GM-6（纯 GDN + EST-PTR）显存骨干 + Layer 1 后挂主机 RAM/SSD 常驻多尺度稀疏表 S-EST。

特性：
  - GPU 显存恒定（表权重 50M / 200M / 1B+ 全在主机 RAM 或 NVMe SSD，GPU 仅多 393,216 参数的 SESTFusionBlock）；
  - 第 0 步与 GM-6（sest_rows=0）逐位相同（W_v 零初始化，且局部 fork_rng 不消耗骨干初始化 RNG）；
  - 训练期走 OffloadSparseTable（CPU 向量化 Sparse AdamW，零 GPU 显存增长）；
  - 推理期可挂 AsyncSSDSESTReader：在 Layer 0 开算前异步提交 NVMe 预取，Layer 1 结束后取回融合，I/O 完全与前两层 GPU 计算重叠。
"""
import os
import torch
import torch.nn as nn

from baseline_gdn_mem import build_gdn_ptr
from s_est_table import sest_hashes, OffloadSparseTable, SESTFusionBlock, AsyncSSDSESTReader


class _LayerWithSEST(nn.Module):
    """包在 GatedDeltaNetBlock 外面：正常跑完本层后，取回本步的 S-EST 查表结果并做上下文门控融合。"""

    def __init__(self, block: nn.Module, fusion: SESTFusionBlock, ctx_ref: dict):
        super().__init__()
        self.block = block
        self.fusion = fusion
        self.__dict__['_ctx_ref'] = ctx_ref

    def forward(self, hidden_states, *args, **kwargs):
        outputs = self.block(hidden_states, *args, **kwargs)
        ctx = self._ctx_ref
        if ctx.get('active', False) and not getattr(self, 'sest_off', False):
            h = outputs[0]
            if ctx.get('async_handle') is not None:
                rows_flat = ctx['ssd_reader'].finish(ctx['async_handle'], device=h.device)
                ctx['async_handle'] = None
                rows_4 = rows_flat.view(h.shape[0], h.shape[1], 4, self.fusion.row_dim)
            else:
                rows_4 = ctx['rows_4']
            h = self.fusion(h, rows_4)
            outputs = (h,) + outputs[1:]
        return outputs


class GDNSESTWrapper(nn.Module):
    """统一训练与推理接口：forward_loss(ids, targets) -> (loss, None) 与 forward(ids) -> (logits, None)。
    sest_rows=0 时退化为纯 GM-6（零新增参数、零融合块），作严格配对基线。"""

    def __init__(self, sest_rows: int = 0, row_dim: int = 128, inject_layer: int = 1,
                 init_seed: int = 2024, sest_dropout: float = 0.0, storage_dtype=torch.bfloat16,
                 alloc_table: bool = True, shrink_ffn: int = 0):
        super().__init__()
        torch.manual_seed(init_seed)
        self.model = build_gdn_ptr()
        self.shrink_ffn = int(shrink_ffn)
        if self.shrink_ffn > 0:
            # 把第 1 层的 FFN 从 2016 缩到 shrink_ffn，抵掉融合块多出的激活参数，使总激活参数 <= GM-6（0 = 不缩，阶段一原样）
            from cm_moe_v2 import _shrink_layer_mlp_to
            _shrink_layer_mlp_to(self.model.model.layers[1], self.shrink_ffn, init_seed + 1301)
        self.sest_rows = int(sest_rows)
        self.row_dim = int(row_dim)
        self.inject_layer = int(inject_layer)
        self._sest_ctx = {'active': False, 'rows_4': None, 'async_handle': None, 'ssd_reader': None}
        self.sest_table = None
        self.ssd_reader = None
        if self.sest_rows > 0:
            with torch.random.fork_rng():
                torch.manual_seed(init_seed + 1009)
                fusion = SESTFusionBlock(hidden_size=768, row_dim=self.row_dim, dropout=sest_dropout)
            layers = self.model.model.layers
            layers[self.inject_layer] = _LayerWithSEST(layers[self.inject_layer], fusion, self._sest_ctx)
            if alloc_table:
                self.sest_table = OffloadSparseTable(
                    num_rows=self.sest_rows, row_dim=self.row_dim, init_std=0.02,
                    storage_dtype=storage_dtype, seed=init_seed + 2017)

    @property
    def gpu_params(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def total_params(self):
        return self.gpu_params + (self.sest_table.num_params if self.sest_table is not None else 0)

    def attach_ssd_reader(self, bin_path: str, workers: int = 4):
        """推理模式：挂载 NVMe 异步读取器（可释放 RAM 里的 sest_table）。"""
        assert self.sest_rows > 0
        if self.ssd_reader is not None:
            self.ssd_reader.close()
        self.ssd_reader = AsyncSSDSESTReader(
            bin_path, num_rows=self.sest_rows, row_dim=self.row_dim, dtype=torch.bfloat16, workers=workers)
        self._sest_ctx['ssd_reader'] = self.ssd_reader

    def _prepare_sest(self, ids):
        if self.sest_rows <= 0:
            self._sest_ctx['active'] = False
            return
        B, T = ids.shape
        h_idx = sest_hashes(ids, self.sest_rows)                         # (B, T, 4)
        flat = h_idx.reshape(-1)
        if self.ssd_reader is not None:
            # 推理期异步预取：在 Layer 0 开算前立刻发给 NVMe 线程池，与 Layer 0 + Layer 1 GPU 计算完全重叠
            self._sest_ctx['async_handle'] = self.ssd_reader.prefetch_async(flat.detach().cpu())
            self._sest_ctx['rows_4'] = None
        else:
            rows_flat = self.sest_table.gather(flat)
            self._sest_ctx['rows_4'] = rows_flat.view(B, T, 4, self.row_dim)
            self._sest_ctx['async_handle'] = None
        self._sest_ctx['active'] = True

    def _clear_sest(self):
        self._sest_ctx['active'] = False
        self._sest_ctx['rows_4'] = None
        self._sest_ctx['async_handle'] = None

    def forward_loss(self, ids, targets, fused_ce=True, **_):
        labels = torch.cat([targets[:, -1:], targets[:, :-1]], dim=1)
        self._prepare_sest(ids)
        try:
            out = self.model(input_ids=ids, labels=labels, mem_ids=ids)
            return out.loss, None
        finally:
            self._clear_sest()

    @torch.no_grad()
    def forward(self, x, state=None, pos_offset=0):
        self._prepare_sest(x)
        try:
            return self.model(input_ids=x, mem_ids=x).logits, None
        finally:
            self._clear_sest()

    def save_checkpoint(self, out_dir: str, export_ssd_bin: bool = True):
        os.makedirs(out_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(out_dir, 'model.pt'))
        if self.sest_table is not None and export_ssd_bin:
            self.sest_table.export_ssd_bin(os.path.join(out_dir, 'sest_table.bin'))

    def load_gpu_weights(self, pt_path: str):
        self.load_state_dict(torch.load(pt_path, map_location='cpu', weights_only=True), strict=True)
