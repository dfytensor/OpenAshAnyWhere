# -*- coding: utf-8 -*-
"""test_decode_fp32_160k.py — 新旗舰 dms@160k 的解码一致性复核：与 dms@80k 并排、同一组窗口、fp32 与 bf16 各测一遍
背景：test_loom_decode 在 dms@160k 上测得 logits|Δ| 均值约为 80k 系模型的 1.7–2 倍（相对 logits std 为 2.0% 对 1.0–1.9%）。
口径：T=512，prefill P=256 + 逐 token 解码 256 步，对整段前向；窗口 @1000 与 @40000。
  bf16 = autocast（评测口径）；fp32 = 关闭 autocast 且关闭 TF32（cuBLAS）。
判读（先于结果写下）：
  (a) dms@160k 的 fp32 偏差与 dms@80k 同量级（均值之比在 0.5–2 倍之间）且 ppl 差 ≤ 0.02 → "与 80k 同性质，属解码路径固有偏差"；
  (b) dms@160k 的 fp32 偏差 > dms@80k 的 2 倍 → "新模型确有更大的增量/整段分歧，需进一步定位"。
  bf16 的数字只作参考（噪声更大）。
"""
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

torch.cuda.set_per_process_memory_fraction(0.30)
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build
from ckpt_guard import assert_zip_integrity
from fastdata import load_stream

DEV = 'cuda'
torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt').cuda()
val = stream[-200_000:]
AC = torch.autocast('cuda', dtype=torch.bfloat16)
NOAC = torch.autocast('cuda', dtype=torch.bfloat16, enabled=False)


def load(arch, path):
    assert_zip_integrity(path, path.split('/')[-2])
    torch.manual_seed(2024)
    m = build(arch)
    ret = m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, ret
    return m.eval().cuda()


@torch.no_grad()
def run(m, ids, P, ac):
    T = ids.shape[1] - 1
    tgt = ids[0, 1:]
    with ac:
        full, _ = m(ids[:, :-1])
    full = full.float()[0]
    with ac:
        _, st = m(ids[:, :P])
    inc = []
    for t in range(P, T):
        with ac:
            lg, st = m(ids[:, t:t + 1], state=st, pos_offset=t)
        inc.append(lg[0, 0].float())
    inc = torch.stack(inc, 0)
    A, B = full[P:], inc
    dif = (A - B).abs()
    ce_a = F.cross_entropy(A, tgt[P:]).item()
    ce_b = F.cross_entropy(B, tgt[P:]).item()
    return dict(mean=dif.mean().item(), mx=dif.max().item(), sd=A.std().item(),
                agree=(A.argmax(-1) == B.argmax(-1)).float().mean().item() * 100,
                ppl_a=math.exp(ce_a), ppl_b=math.exp(ce_b))


MODELS = [('dms@160k', 'v53dms', '/mnt/e/OpenASH_loom/full_v53dms_160k/model.pt'),
          ('dms@80k', 'v53dms', '/mnt/f/OpenASH2605/full_v53dms_80k/model.pt')]
res = {}
for tag, arch, path in MODELS:
    m = load(arch, path)
    for mode in ('fp32', 'bf16'):
        torch.backends.cuda.matmul.allow_tf32 = (mode != 'fp32')
        torch.backends.cudnn.allow_tf32 = (mode != 'fp32')
        ac = NOAC if mode == 'fp32' else AC
        for off in (1000, 40000):
            ids = val[off:off + 513].view(1, -1)
            t0 = time.time()
            r = run(m, ids, 256, ac)
            res[(tag, mode, off)] = r
            print('%-8s %-4s 窗口@%-5d logits|Δ| 均值 %.4e（std 的 %.2f%%）最大 %.4e（%.0f%%）| argmax 一致 %.2f%% | ppl 整段 %.3f vs 解码 %.3f | %.0fs'
                  % (tag, mode, off, r['mean'], r['mean'] / r['sd'] * 100, r['mx'], r['mx'] / r['sd'] * 100, r['agree'],
                     r['ppl_a'], r['ppl_b'], time.time() - t0), flush=True)
    del m
    torch.cuda.empty_cache()

print()
print('=== 判读（先于结果写下的标准）===')
for off in (1000, 40000):
    a, b = res[('dms@160k', 'fp32', off)], res[('dms@80k', 'fp32', off)]
    ratio = a['mean'] / b['mean']
    dppl = abs(a['ppl_a'] - a['ppl_b'])
    verdict = ('与 80k 同性质：解码路径固有偏差' if 0.5 <= ratio <= 2.0 and dppl <= 0.02
               else '新模型的增量/整段分歧明显大于 80k，需进一步定位')
    print('  fp32 窗口@%-5d：均值之比（160k/80k）= %.2f | 160k ppl 差 %.4f → %s' % (off, ratio, dppl, verdict))
print('DECODE FP32 RECHECK DONE')
