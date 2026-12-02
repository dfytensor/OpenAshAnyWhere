# -*- coding: utf-8 -*-
"""probe_recall_light.py — 与训练并行的轻量召回探针（Windows 原生；显存硬上限约 1.3GB）
算法与官方 bench_longrange 的 A@384 / B（召回）段完全相同（同窗口、同采样器与种子），只把批拆小、数据留在 CPU 内存。
每个模型单独上 GPU。输出：A@384 的 ppl、五 gap 的重复段/新鲜段 CE 与 gain。
同时给出 dms@80k 与 GDN@160k 的同场结果，用于和官方归档比对（验证探针本身）。
"""
import math
import sys
import time

import torch
import torch.nn.functional as F

torch.cuda.set_per_process_memory_fraction(0.052)
sys.path.insert(0, r'F:\OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity
from train_ab import build

DEV = 'cuda'
DATA = r'F:\OpenASH2605\minimind_data\pretrain_cached_1270238_384.pt'
MODELS = [('dsk@80k', 'v53dsk', r'E:\OpenASH_loom\full_v53dsk_80k\model.pt'),
          ('dms@80k', 'v53dms', r'F:\OpenASH2605\full_v53dms_80k\model.pt'),
          ('GDN@160k', 'gdn', r'F:\OpenASH2605\full_gdn_160k\model.pt')]
AC = torch.autocast('cuda', dtype=torch.bfloat16)
t0 = time.time()
assert_zip_integrity(DATA, 'training data cache (source zip)')
raw = torch.load(DATA, map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
del raw
val_stream = stream[-200_000:]
print('data loaded on CPU in %.0fs (%d tokens)' % (time.time() - t0, stream.numel()), flush=True)


def load(arch, path):
    assert_zip_integrity(path, path)
    torch.manual_seed(2024)
    m = build(arch)
    ret = m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, ret
    return m.eval().to(DEV)


@torch.no_grad()
def eval_len384(m, n_win=512, bs=2):
    """bench_longrange.eval_len(L=384) 同口径：n 个等距窗口，token 加权平均 CE（微批 2 条以适应显存上限）"""
    L = 384
    n = min(n_win, (val_stream.shape[0] - 1) // (L + 1))
    stride = max(1, (val_stream.shape[0] - L - 1) // n)
    starts = (torch.arange(0, n) * stride).tolist()
    tot, cnt = 0.0, 0
    for s in range(0, n, bs):
        win = torch.stack([val_stream[i:i + L + 1] for i in starts[s:s + bs]]).to(DEV)
        with AC:
            loss, _ = m.forward_loss(win[:, :L], win[:, 1:], fused_ce=True)
        tot += loss.item() * win[:, :L].numel()
        cnt += win[:, :L].numel()
    ce = tot / cnt
    return ce, math.exp(ce)


@torch.no_grad()
def token_ce(m, ids):
    """bench_longrange.per_token_ce 逐条序列计算（结果与整批一致）→ (S-1,)"""
    with AC:
        logits, _ = m(ids)
    t = ids[0, 1:]
    lp = torch.log_softmax(logits[0, :-1].float(), -1)
    ce = -lp.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    del lp, logits
    return ce


@torch.no_grad()
def recall_ce(m, gap, A_SPAN=24, PREFIX=64, BS=16, NBATCH=6):
    """bench_longrange.recall_ce 同口径（生成器重置为 99；同 span 配对）→ (重复段 CE, 新鲜段 CE)"""
    gen = torch.Generator(device='cpu').manual_seed(99)
    seq_len = PREFIX + A_SPAN + gap + A_SPAN
    ce_r_sum, ce_f_sum, n = 0.0, 0.0, 0
    lo = PREFIX + A_SPAN + gap - 1
    hi = PREFIX + 2 * A_SPAN + gap - 1
    for _ in range(NBATCH):
        starts = torch.randint(0, stream.shape[0] - seq_len - 1, (BS,), generator=gen)
        for i in starts.tolist():
            pre = stream[i:i + PREFIX]
            A = stream[i + PREFIX:i + PREFIX + A_SPAN]
            gap_tok = stream[i + PREFIX + A_SPAN:i + PREFIX + A_SPAN + gap]
            j = torch.randint(0, stream.shape[0] - A_SPAN - 1, (1,), generator=gen).item()
            rep = torch.cat([pre, A, gap_tok, A]).unsqueeze(0).to(DEV)
            fre = torch.cat([pre, A, gap_tok, stream[j:j + A_SPAN]]).unsqueeze(0).to(DEV)
            ce_r_sum += token_ce(m, rep)[lo:hi].sum().item()
            ce_f_sum += token_ce(m, fre)[lo:hi].sum().item()
            n += hi - lo
    return ce_r_sum / n, ce_f_sum / n


GAPS = [32, 64, 128, 256, 384]
out = {}
for tag, arch, path in MODELS:
    t1 = time.time()
    m = load(arch, path)
    ce, ppl = eval_len384(m)
    row = {'ppl384': ppl}
    print('%-9s A@384 ppl %.2f (%.0fs) | recall ' % (tag, ppl, time.time() - t1), end='', flush=True)
    for gap in GAPS:
        r, f = recall_ce(m, gap)
        row[gap] = (r, f, f - r)
        print('g%d rep %.2f gain %+.2f  ' % (gap, r, f - r), end='', flush=True)
    print('| %.0fs' % (time.time() - t1), flush=True)
    out[tag] = row
    del m
    torch.cuda.empty_cache()
print('peak VRAM allocated by this probe: %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
import json
json.dump({k: {('ppl384' if kk == 'ppl384' else str(kk)): v for kk, v in r.items()} for k, r in out.items()},
          open(r'F:\OpenASH2605\probe_recall_light.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('LIGHT RECALL PROBE DONE -> probe_recall_light.json')
