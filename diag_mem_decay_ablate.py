# -*- coding: utf-8 -*-
"""diag_mem_decay_ablate.py — dmk 独有的远端损失是否来自永久转移表的累积（零训练消融；GPU 空闲时约 2 分钟）
   背景（diag_pos_long / diag_pos_ablate）：位置钳到 383 之后 dms 的远端损失追平 GDN，dmk 仍落后约 1.3%。
   做法：dmk@160k，L=2048，位置钳到 383；按 384 一段做续块前向（状态携带），每段之间把状态乘一个系数：
     a_mem   主记忆 MEM 头（头 0–2，移位的永久转移表）的状态 × a_mem
     a_write 主记忆另外 5 个学习衰减头 × a_write
     a_dm    侧记忆 × a_dm
   a=1 即普通续块前向（参照）。若小的 a_mem（如 0.5 / 0）明显改善远端损失 → 转移表的累积是主因 → "给永久头一个慢衰减"值得做训练实验。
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
CK = '/mnt/e/OpenASH_loom/full_v53dmk_160k/model.pt'
assert_zip_integrity(CK, 'full_v53dmk_160k')
torch.manual_seed(2024)
m = build('v53dmk')
ret = m.load_state_dict(torch.load(CK, map_location='cpu', weights_only=True), strict=False)
assert not ret.missing_keys and not ret.unexpected_keys, ret
m.eval().to(DEV)
MH = m.decoder_layers[0].self_attention_linear.mem_heads          # 3
H = m.decoder_layers[0].self_attention_linear.heads               # 8
L, CH = 2048, 384
starts = list(range(0, val.shape[0] - L - 1, L + 1))
wins = [val[i:i + L + 1] for i in starts]
print('L=%d windows=%d | MEM heads 0..%d of %d | pos clamp 383' % (L, len(wins), MH - 1, H))


@torch.no_grad()
def run(a_mem, a_write, a_dm, bs=8):
    tot = torch.zeros(L, device=DEV, dtype=torch.float64)
    for s in range(0, len(wins), bs):
        win = torch.stack(wins[s:s + bs]).to(DEV)
        st = None
        ces = []
        for c0 in range(0, L, CH):
            ids = win[:, c0:c0 + CH]
            with AC:
                logits, st = m(ids, state=st, pos_offset=c0)
            lp = torch.log_softmax(logits.float(), -1)
            ces.append(-lp.gather(-1, win[:, c0 + 1:c0 + CH + 1, None]).squeeze(-1))
            del lp
            if c0 + CH < L:                                   # 段间：给状态做衰减（下一段才会用到）
                for ly in st:
                    kv = ly[1]
                    if a_mem != 1.0:
                        kv[0][:, :MH] *= a_mem
                    if a_write != 1.0:
                        kv[0][:, MH:] *= a_write
                    if a_dm != 1.0:
                        kv[1].mul_(a_dm)
        tot += torch.cat(ces, 1).double().sum(0)
        del logits
    return (tot / len(wins)).cpu()


m.max_seq_len = 384
out = {}
for a_mem, a_write, a_dm in ((1.0, 1.0, 1.0), (0.9, 1.0, 1.0), (0.5, 1.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 0.0), (1.0, 0.5, 1.0)):
    c = run(a_mem, a_write, a_dm)
    near, far = math.exp(c[64:384].mean().item()), math.exp(c[1024:].mean().item())
    out['mem%s_write%s_dm%s' % (a_mem, a_write, a_dm)] = dict(overall=math.exp(c.mean().item()), near=near, far=far)
    print('a_mem %-4s a_write %-4s a_dm %-4s | overall ppl %.3f | near(64-384) %.3f | far(1024-2048) %.3f' % (
        a_mem, a_write, a_dm, math.exp(c.mean().item()), near, far), flush=True)
json.dump(out, open('/mnt/f/OpenASH2605/diag_mem_decay_ablate.json', 'w'))
print('saved -> diag_mem_decay_ablate.json | DIAG MEM DECAY ABLATE DONE')
