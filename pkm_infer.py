# -*- coding: utf-8 -*-
"""pkm_infer.py — 训练好的 PKM 模型的真实解码测速：预填充 + 带状态逐 token 生成；值表分别放显存 / 主机内存 / SSD。

为什么要有它：训练与评测里值表一直在显存，此前「SSD 常驻」只体现在容量不占激活预算；此前的流式测速每步只喂一个 token、
不携带状态，量的是单步前向开销而不是真实生成。这里做的是真实路径：
  预填充（分块内核，写出卷积状态 + 递归状态 + EST-PTR 指针状态）→ 逐 token（FLA `fused_recurrent`，T=1）贪心解码。
值表来源（--source）：
  vram : 值表 bf16 放显存（参照）；
  ram  : 值表 bf16 放主机内存（锁页），每次查表取 8 行再拷到显存；
  ssd  : 值表 bf16 裸文件放盘，每次查表对盘发 8 次 O_DIRECT 随机读（绕过页缓存，保证是真盘读）。
正确性（--check）：生成结束后把「提示 + 生成」整段做一次无状态前向，与逐步解码收集的 logits 逐位比较。
用法（GPU 空闲时）：python pkm_infer.py --run /mnt/e/OpenASH_loom/ufw_b640 --source ssd --prompt_len 256 --gen 256 --check
"""
import argparse
import hashlib
import json
import os
import sys
import time
import types
from contextlib import nullcontext

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import spm                                                        # noqa: E402
from spm import AsyncSSDPKMReader                                  # noqa: E402
from ufw_data import UFWCorpus                                     # noqa: E402


class StatefulDecoder:
    """预填充 + 逐步解码。每步：主干（带 Cache）→ lm_head → EST-PTR（带指针状态）。"""

    def __init__(self, wrapper, autocast=True):
        self.w = wrapper
        self.core = wrapper.model                      # GatedDeltaNetPtrForCausalLM
        self.ac = torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext()

    def _head(self, h, ids, ptr_state):
        lg = self.core.lm_head(h)
        if getattr(self.core, 'ptr_off', False):
            return lg, ptr_state
        return self.core.est_ptr(h, lg, ids, ptr_state=ptr_state, need_state=True)

    @torch.no_grad()
    def prefill(self, ids):
        with self.ac:
            out = self.core.model(input_ids=ids, use_cache=True)
        h = out[0]
        cache = out[1] if isinstance(out, tuple) else out.past_key_values
        lg, pst = self._head(h, ids, None)
        return cache, pst, lg[:, -1]

    @torch.no_grad()
    def step(self, tok, cache, pst):
        with self.ac:
            out = self.core.model(input_ids=tok, past_key_values=cache, use_cache=True)
        h = out[0]
        lg, pst = self._head(h, tok, pst)
        return lg[:, -1], pst


def build_for_inference(run_dir, source, ssd_dir=None, workers=8, direct=True, io_stats=None):
    recs = [json.loads(l_) for l_ in open(os.path.join(run_dir, 'log.jsonl'), encoding='utf-8') if l_.strip()]
    mdl = next(r for r in recs if r.get('msg') == 'model')
    cfg = mdl['pkm_cfg']

    def light_init(self, num_rows, row_dim, init_std=0.02, device='cuda', seed=2024, state_dtype='fp32'):
        # 推理只需要值表（bf16），不分配 Adam 矩
        self.state_dtype = torch.float32
        self.V = torch.empty(num_rows, row_dim, dtype=torch.bfloat16)
        self.m = self.v = None
        self.row_step = torch.zeros(num_rows, dtype=torch.int32)
        self._pending = []
        self._anchor = torch.zeros(1, requires_grad=True)

    orig = spm.GpuSparseTable.__init__
    spm.GpuSparseTable.__init__ = light_init
    try:
        model = spm.GDNPKMWrapper(layers=tuple(cfg['layers']), n_side=cfg['n_side'], d_half=cfg['d_half'], d_v=cfg['d_v'],
                                  k=cfg['k'], shrink_ffn=cfg['shrink_ffn'], init_seed=2024, device='cpu')
    finally:
        spm.GpuSparseTable.__init__ = orig
    sd = torch.load(os.path.join(run_dir, 'model.pt'), map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    tabs = torch.load(os.path.join(run_dir, 'pkm_tables.pt'), map_location='cpu', weights_only=True)
    for n_, mem in enumerate(model.mems):
        mem.table.V.copy_(tabs[str(n_)])
    del sd, tabs
    model.model.to('cuda')                              # only the backbone (dense params + buffers); tables are placed below
    model.eval()

    readers = []
    for n_, mem in enumerate(model.mems):
        tb = mem.table
        if source == 'vram':
            tb.V = tb.V.to('cuda')

            def gather_vram(self, idx):
                return self.V.index_select(0, idx.reshape(-1))
            tb.gather = types.MethodType(gather_vram, tb)
        elif source == 'ram':
            tb.V = tb.V.pin_memory()

            def gather_ram(self, idx):
                rows = idx.reshape(-1).to('cpu')
                return self.V.index_select(0, rows).to('cuda', non_blocking=True)
            tb.gather = types.MethodType(gather_ram, tb)
        elif source == 'ssd':
            path = os.path.join(ssd_dir or run_dir, 'pkm_final_L%d.bin' % cfg['layers'][n_])
            rd = AsyncSSDPKMReader(path, cfg['n_side'] ** 2, cfg['d_v'], workers=workers, direct=direct)
            readers.append(rd)
            tb.V = None
            tb.reader = rd

            def gather_ssd(self, idx):
                rows = idx.reshape(-1).to('cpu')
                if io_stats is not None:
                    torch.cuda.synchronize()
                    t_ = time.perf_counter()
                    out = self.reader.read_parallel(rows, device='cuda')
                    torch.cuda.synchronize()
                    io_stats.append(time.perf_counter() - t_)
                    return out
                return self.reader.read_parallel(rows, device='cuda')
            tb.gather = types.MethodType(gather_ssd, tb)
        else:
            raise ValueError(source)
    return model, cfg, readers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--source', choices=['vram', 'ram', 'ssd'], required=True)
    ap.add_argument('--ssd_dir', default='', help='where the pkm_final_L*.bin files live (default: inside the run dir)')
    ap.add_argument('--no_direct', action='store_true', help='SSD: use buffered reads (page cache) instead of O_DIRECT')
    ap.add_argument('--prompt_len', type=int, default=256)
    ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--warmup', type=int, default=32)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--fp32', action='store_true', help='no bf16 autocast (numerics reference for --check)')
    ap.add_argument('--no_pkm', action='store_true', help='--check diagnostics: switch the PKM layers off')
    ap.add_argument('--no_ptr', action='store_true', help='--check diagnostics: switch the EST-PTR pointer head off')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    val = UFWCorpus('/mnt/f/OpenASH_data/ufw_zh_tokens', [10], 384)
    total = a.prompt_len + a.gen
    ids_prompt = val.val_windows(0, 1, total).to('cuda')            # [1, total+1] real held-out text
    ids_prompt = ids_prompt[:, :a.prompt_len].contiguous()

    io_stats = [] if a.source == 'ssd' else None
    model, cfg, readers = build_for_inference(a.run, a.source, ssd_dir=a.ssd_dir, workers=a.workers,
                                              direct=(not a.no_direct), io_stats=io_stats)
    if a.no_pkm:
        for w_ in model.wraps:
            w_.mem_off = True
    if a.no_ptr:
        model.model.ptr_off = True
    dec = StatefulDecoder(model, autocast=(not a.fp32))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # warmup: short prefill + a few steps (also compiles / autotunes kernels)
    cache, pst, lg = dec.prefill(ids_prompt[:, :16])
    for _ in range(a.warmup):
        lg, pst = dec.step(lg.argmax(-1, keepdim=True), cache, pst)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    cache, pst, lg = dec.prefill(ids_prompt)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    steps = []
    if io_stats is not None:
        io_stats.clear()
    gen = []
    t0 = time.perf_counter()
    for t_ in range(a.gen):
        steps.append(lg.float())
        tok = lg.argmax(-1, keepdim=True)
        gen.append(int(tok.item()))
        lg, pst = dec.step(tok, cache, pst)
    torch.cuda.synchronize()
    t_decode = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    step_logits = torch.stack(steps, dim=1)                        # [1, gen, V]

    res = {'run': os.path.basename(a.run.rstrip('/')), 'source': a.source, 'direct': (a.source != 'ssd') or (not a.no_direct),
           'autocast_bf16': (not a.fp32), 'no_pkm': a.no_pkm, 'no_ptr': a.no_ptr,
           'pkm_cfg': cfg,
           'total_params': 105_691_270 + 0, 'prompt_len': a.prompt_len, 'gen': a.gen,
           'prefill_s': round(t_prefill, 4), 'prefill_tok_per_s': round(a.prompt_len / t_prefill, 1),
           'decode_ms_per_tok': round(t_decode / a.gen * 1e3, 3), 'decode_tok_per_s': round(a.gen / t_decode, 2),
           'peak_vram_gb': round(peak_gb, 3)}
    res['total_params'] = int(sum(p.numel() for p in model.parameters()) + sum(m_.table.V.numel() if m_.table.V is not None else cfg['n_side'] ** 2 * cfg['d_v'] for m_ in model.mems))
    if io_stats is not None and io_stats:
        s = torch.tensor(io_stats)
        res['ssd_io_ms_per_lookup'] = {'mean': round(float(s.mean()) * 1e3, 4), 'p50': round(float(s.median()) * 1e3, 4),
                                       'p99': round(float(s.quantile(0.99)) * 1e3, 4), 'n': int(s.numel())}
        res['ssd_io_ms_per_tok_est'] = round(float(s.sum()) / a.gen * 1e3, 3)

    if a.check:
        seq = torch.cat([ids_prompt, torch.tensor(gen, dtype=torch.long, device='cuda').unsqueeze(0)], dim=1)
        with torch.no_grad(), dec.ac:
            full, _ = model(seq)                                    # 无状态整段前向（同一种值表来源）
        ref = full[:, a.prompt_len - 1:-1].float()
        d = (step_logits - ref).abs()
        res['check_max_abs'] = float(d.max())
        res['check_mean_abs'] = float(d.mean())
        res['check_frac_gt'] = {'0.5': round(float((d > 0.5).float().mean()), 5), '1': round(float((d > 1.0).float().mean()), 5),
                                '2': round(float((d > 2.0).float().mean()), 5)}
        res['check_argmax_agree'] = '%d/%d' % (int((step_logits.argmax(-1) == ref.argmax(-1)).sum()), a.gen)
        res['gen_sha8'] = hashlib.sha256(torch.tensor(gen, dtype=torch.int64).numpy().tobytes()).hexdigest()[:8]

    txt = json.dumps(res, ensure_ascii=False, indent=1)
    print(txt)
    out = 'pkm_infer_%s_%s' % (os.path.basename(a.run.rstrip('/')), a.source + (('_' + a.tag) if a.tag else ''))
    open(out + '.json', 'w', encoding='utf-8').write(txt + '\n')
    for rd in readers:
        rd.close()


if __name__ == '__main__':
    main()
