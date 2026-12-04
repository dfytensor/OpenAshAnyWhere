# -*- coding: utf-8 -*-
"""diag_pos_long.py — 长上下文的分位置损失（零训练诊断；WSL 训练栈；数据走 fastdata 完整性门）
   问题：dmk 对 GDN 的长上下文劣势（@2048 是唯一落后的长度；C-Eval 的 1500 token 提示上差距翻倍）是否随位置增大？
   做法：L=1024 与 L=2048 的不重叠窗口（验证切片的最后 20 万 token），逐位置 CE 对窗口取平均，再按 16 个桶汇总。
   若 dmk−GDN 的差只在位置 > 384（训练长度）之后才出现或明显变大 → 位置外推问题；若在各位置均匀 → 不是位置问题。
"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity
from fastdata import load_stream
from train_ab import build

DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
val = stream[-200_000:]
del stream
MODELS = [('dmk@160k', 'v53dmk', '/mnt/e/OpenASH_loom/full_v53dmk_160k/model.pt'),
          ('dms@160k', 'v53dms', '/mnt/e/OpenASH_loom/full_v53dms_160k/model.pt'),
          ('GDN@320k', 'gdn', '/mnt/e/OpenASH_loom/full_gdn_320k/model.pt')]
NB = 16


@torch.no_grad()
def pos_ce(m, L, bs=8):
    starts = list(range(0, val.shape[0] - L - 1, L + 1))
    tot = torch.zeros(L, device=DEV, dtype=torch.float64)
    for s in range(0, len(starts), bs):
        win = torch.stack([val[i:i + L + 1] for i in starts[s:s + bs]]).to(DEV)
        with AC:
            logits, _ = m(win[:, :-1])
        lp = torch.log_softmax(logits.float(), -1)                 # (B, L, V)：输入 L 个 token，预测第 1..L 个
        ce = -lp.gather(-1, win[:, 1:, None]).squeeze(-1)           # (B, L)：位置 i 预测第 i+1 个 token
        tot += ce.double().sum(0)
        del logits, lp, ce
    return tot / len(starts)


res = {}
for name, arch, path in MODELS:
    assert_zip_integrity(path, path.split('/')[-2])
    torch.manual_seed(2024)
    m = build(arch)
    ret = m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, (name, ret)
    m.eval().to(DEV)
    for L in (1024, 2048):
        c = pos_ce(m, L).cpu()
        res[(name, L)] = c
        bl = L // NB
        buckets = [c[i * bl:(i + 1) * bl].mean().item() for i in range(NB)]
        print('%-9s L=%-4d overall ppl %.3f | 16 buckets (nats): %s' % (name, L, math.exp(c.mean().item()), ' '.join('%.3f' % b for b in buckets)), flush=True)
    del m
    torch.cuda.empty_cache()

print()
for L in (1024, 2048):
    bl = L // NB
    print('=== L=%d: dmk − GDN and dms − GDN per bucket of %d positions (nats; positive = worse than GDN) ===' % (L, bl))
    print('%-12s | %s' % ('positions', ' '.join('%6d' % ((i + 1) * bl) for i in range(NB))))
    for a in ('dmk@160k', 'dms@160k'):
        ca, cg = res[(a, L)], res[('GDN@320k', L)]
        d = [(ca[i * bl:(i + 1) * bl].mean() - cg[i * bl:(i + 1) * bl].mean()).item() for i in range(NB)]
        print('%-12s | %s' % (a[:3] + ' − GDN', ' '.join('%+6.3f' % x for x in d)))
    cg = res[('GDN@320k', L)]
    for a in ('dmk@160k', 'dms@160k'):
        ca = res[(a, L)]
        d = [((ca[i * bl:(i + 1) * bl].mean() / cg[i * bl:(i + 1) * bl].mean() - 1) * 100).item() for i in range(NB)]
        print('%-12s | %s' % (a[:3] + ' rel %', ' '.join('%+6.1f' % x for x in d)))
    print()
json_out = {'%s|%d' % (n, L): [float(x) for x in res[(n, L)].tolist()] for n, _, _ in MODELS for L in (1024, 2048)}
import json
json.dump(json_out, open('/mnt/f/OpenASH2605/diag_pos_long.json', 'w'))
print('saved -> diag_pos_long.json | DIAG POS LONG DONE')
