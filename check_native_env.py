# -*- coding: utf-8 -*-
"""check_native_env.py — Windows 原生环境一致性门（在原生跑验收链之前必须通过）
验收链的脚本（SFT / C-Eval / GRPO）依赖 pandas / pyarrow / jieba，只有 Windows 的 .venv 齐全；
但预训练与官方 bench 都在 WSL 栈里完成（torch 2.11 / cu128）。本脚本在 Windows 栈（torch 2.12 / cu130）
上重算新旗舰 dms@160k 的两个已知量，并与记录比对：
  (1) 训练期末验证 loss（256 窗口协议，train_ab.evaluate 同口径）：记录 2.0182（ppl 7.52）
  (2) 官方 bench @384（512 窗口，bench_longrange.eval_len 同口径）：记录值取自 longrange_results_scale4ep.json
判读（先于结果写下）：两项相对偏差均 ≤ 0.3% → 原生环境与训练环境一致，验收链可在原生跑；否则不得在原生跑。
"""
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, r'F:\OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity
from train_ab import build

DEV = 'cuda'
DATA = r'F:\OpenASH2605\minimind_data\pretrain_cached_1270238_384.pt'
CK = r'E:\OpenASH_loom\full_v53dms_160k\model.pt'
RES = r'F:\OpenASH2605\v35_release\results\longrange_results_scale4ep.json'
REC_VAL_LOSS = 2.0182
TOL = 0.003
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print('torch', torch.__version__, '| cuda', torch.version.cuda, flush=True)

t0 = time.time()
assert_zip_integrity(DATA, 'training data cache')
print('data CRC ok (%.0fs)' % (time.time() - t0), flush=True)
t1 = time.time()
raw = torch.load(DATA, map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw]).to(DEV)
del raw
val = stream[-200_000:]
print('data loaded: %d tokens (%.0fs)' % (stream.numel(), time.time() - t1), flush=True)
del stream

assert_zip_integrity(CK, 'dms@160k')
torch.manual_seed(2024)
m = build('v53dms')
ret = m.load_state_dict(torch.load(CK, map_location='cpu', weights_only=True), strict=False)
assert not ret.missing_keys and not ret.unexpected_keys, ret
m.eval().to(DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)


@torch.no_grad()
def train_protocol_val():
    """train_ab.evaluate 同口径：256 窗口，T=384，bs=32，fused CE 的 token 加权平均"""
    vw = val.unfold(0, 385, 1)
    n_win = min(256, vw.shape[0])
    stride = max(1, vw.shape[0] // n_win)
    starts = torch.arange(0, n_win, device=DEV) * stride
    tot, cnt = 0.0, 0
    for s in range(0, n_win, 32):
        win = vw[starts[s:s + 32]]
        with AC:
            loss, _ = m.forward_loss(win[:, :-1], win[:, 1:], fused_ce=True)
        tot += loss.item() * win[:, :-1].numel()
        cnt += win[:, :-1].numel()
    return tot / cnt


@torch.no_grad()
def bench_len(L=384, n_win=512, bs=32):
    """bench_longrange.eval_len 同口径（L=384 时 bs=32 不受随窗长缩放的影响）"""
    n = min(n_win, (val.shape[0] - 1) // (L + 1))
    stride = max(1, (val.shape[0] - L - 1) // n)
    starts = torch.arange(0, n, device=DEV) * stride
    tot, cnt = 0.0, 0
    for s in range(0, n, bs):
        idx = starts[s:s + bs]
        win = torch.stack([val[i:i + L + 1] for i in idx.tolist()])
        with AC:
            loss, _ = m.forward_loss(win[:, :L], win[:, 1:], fused_ce=True)
        tot += loss.item() * win[:, :L].numel()
        cnt += win[:, :L].numel()
    ce = tot / cnt
    return ce, math.exp(ce)


vl = train_protocol_val()
rec_bench = [x[2] for x in json.load(open(RES, encoding='utf-8'))['A_len_ppl']['full_v53dms_160k']][3]
ce, ppl = bench_len(384)
d1 = abs(vl / REC_VAL_LOSS - 1)
d2 = abs(ppl / rec_bench - 1)
print('(1) train-protocol val loss: native %.4f vs recorded %.4f | rel dev %.3f%%' % (vl, REC_VAL_LOSS, d1 * 100), flush=True)
print('(2) official bench @384    : native %.4f vs recorded %.4f | rel dev %.3f%%' % (ppl, rec_bench, d2 * 100), flush=True)
ok = d1 <= TOL and d2 <= TOL
print('NATIVE ENV CHECK: %s (tolerance %.1f%%)' % ('PASS - the Windows stack agrees with the training stack' if ok
                                                else 'FAIL - do not run the acceptance chain natively', TOL * 100), flush=True)
sys.exit(0 if ok else 1)
