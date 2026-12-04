# -*- coding: utf-8 -*-
"""diag_pos_ablate.py — 位置外推的零训练消融（WSL 训练栈；GPU 空闲时约 1 分钟）
   背景（diag_pos_long.py）：OpenASH 对 GDN 的优势只在训练长度（384）以内，位置 > ~700 后反转为劣势（1900 附近 −2%）。
   OpenASH 的可学习位置嵌入只在位置 0–383 上训练过，> 383 的行是未训练的初始值。三种做法在现有 checkpoint 上对比（L=2048）：
     base      原样（位置钳到 max_seq_len−1 = 2047）
     clamp383  位置钳到 383（> 383 的位置全部使用最后一个训练过的嵌入）
     no_pos    完全去掉位置嵌入（模型自带开关 no_pos）
   若 clamp383 / no_pos 明显改善远端位置的损失 → 位置嵌入的外推是主因；否则是记忆状态在长程上的行为。
"""
import json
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
          ('dms@160k', 'v53dms', '/mnt/e/OpenASH_loom/full_v53dms_160k/model.pt')]
L, NB = 2048, 16
starts = list(range(0, val.shape[0] - L - 1, L + 1))
wins = [val[i:i + L + 1] for i in starts]
print('L=%d windows=%d' % (L, len(wins)))


@torch.no_grad()
def pos_ce(m, bs=8):
    tot = torch.zeros(L, device=DEV, dtype=torch.float64)
    for s in range(0, len(wins), bs):
        win = torch.stack(wins[s:s + bs]).to(DEV)
        with AC:
            logits, _ = m(win[:, :-1])
        lp = torch.log_softmax(logits.float(), -1)
        ce = -lp.gather(-1, win[:, 1:, None]).squeeze(-1)
        tot += ce.double().sum(0)
        del logits, lp, ce
    return (tot / len(wins)).cpu()


out = {}
for name, arch, path in MODELS:
    assert_zip_integrity(path, path.split('/')[-2])
    torch.manual_seed(2024)
    m = build(arch)
    ret = m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, (name, ret)
    m.eval().to(DEV)
    ms0 = m.max_seq_len
    for variant in ('base', 'clamp383', 'no_pos'):
        m.max_seq_len = 384 if variant == 'clamp383' else ms0
        m.no_pos = (variant == 'no_pos')
        c = pos_ce(m)
        bl = L // NB
        buckets = [c[i * bl:(i + 1) * bl].mean().item() for i in range(NB)]
        far = c[1024:].mean().item()
        near = c[64:384].mean().item()
        out['%s|%s' % (name, variant)] = dict(overall=math.exp(c.mean().item()), near=math.exp(near), far=math.exp(far), buckets=buckets)
        print('%-9s %-9s overall ppl %.3f | near(64-384) %.3f | far(1024-2048) %.3f | buckets: %s' % (
            name, variant, math.exp(c.mean().item()), math.exp(near), math.exp(far), ' '.join('%.3f' % b for b in buckets)), flush=True)
    m.max_seq_len, m.no_pos = ms0, False
    del m
    torch.cuda.empty_cache()
json.dump(out, open('/mnt/f/OpenASH2605/diag_pos_ablate.json', 'w'))
print('saved -> diag_pos_ablate.json | DIAG POS ABLATE DONE')
