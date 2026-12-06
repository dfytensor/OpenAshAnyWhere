# -*- coding: utf-8 -*-
"""diag_pos_384.py — 训练过的 dmk / dms 在训练长度以内到底用不用位置嵌入（零训练，GPU 空闲时约 2 分钟）。
   diag_pos_ablate.py（2026-12-05）只看了 L=2048；这里把 L=384（训练长度，全部是训练过的嵌入行）也量一遍，并给出逐位置分桶：
     base      原样
     clamp383  位置钳到 383（只在 L > 384 时有意义）
     no_pos    推理时去掉位置嵌入（模型自带开关 no_pos）
   注意：模型是带着位置嵌入训练的，no_pos 的差值说明「它现在有多依赖位置嵌入」，不是无位置训练（NoPE）的干净检验。
   评测用默认数值路径（不开任何加速开关），与官方 bench 同口径。输出写 diag_pos_384.json。
"""
import json
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity                   # noqa: E402
from fastdata import load_stream                                # noqa: E402
from train_ab import build                                      # noqa: E402

DEV = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True
AC = torch.autocast('cuda', dtype=torch.bfloat16)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
val = stream[-200_000:]
del stream
MODELS = [('dmk@160k', 'v53dmk', '/mnt/e/OpenASH_loom/full_v53dmk_160k/model.pt'),
          ('dms@160k', 'v53dms', '/mnt/e/OpenASH_loom/full_v53dms_160k/model.pt')]


@torch.no_grad()
def pos_ce(m, wins, L, bs=16):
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
for L in (384, 2048):
    starts = list(range(0, val.shape[0] - L - 1, L + 1))
    wins = [val[i:i + L + 1] for i in starts]
    bl = 64
    nb = L // bl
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
            c = pos_ce(m, wins, L)
            buckets = [math.exp(c[i * bl:(i + 1) * bl].mean().item()) for i in range(nb)]
            rec = dict(overall=math.exp(c.mean().item()), buckets=buckets)
            if L == 2048:
                rec['near'] = math.exp(c[64:384].mean().item())
                rec['far'] = math.exp(c[1024:].mean().item())
            out['L%d|%s|%s' % (L, name, variant)] = rec
            print('L=%-4d %-8s %-9s overall ppl %.3f | 位置分桶（每 64）: %s%s' % (
                L, name, variant, rec['overall'], ' '.join('%.3f' % b for b in buckets[:8]),
                '' if L == 384 else ' | near(64-384) %.3f | far(1024-2048) %.3f' % (rec['near'], rec['far'])), flush=True)
        m.max_seq_len, m.no_pos = ms0, False
        del m
        torch.cuda.empty_cache()
    print(flush=True)
for L in (384, 2048):
    for name, _, _ in MODELS:
        b = out['L%d|%s|base' % (L, name)]['overall']
        n = out['L%d|%s|no_pos' % (L, name)]['overall']
        print('L=%d %-8s 推理时去掉位置嵌入：%+.2f%%' % (L, name, (n / b - 1) * 100))
json.dump(out, open('/mnt/f/OpenASH2605/diag_pos_384.json', 'w'))
print('saved -> diag_pos_384.json | DIAG POS 384 DONE')
