# -*- coding: utf-8 -*-
"""train_gdn160k.py — GDN@160k 星标消除战（982M tokens = 2 epochs，与 dme@80k 严格同 token 量）

复刻 full_gdn_80k_fixed 配方：FLA GatedDeltaNet 5 层（106.3M），bs16，warmup 800，
peak 3e-4 余弦到 3e-5，AdamW(0.9,0.95,wd=0.01)，seed 2024，同数据同窗口。
步数 80k→160k（token 量与 dme@80k 完全对齐）。

v5.4-LC（2026-12-06）：加三个可选项，用于长序列续训（与 train_ab.py 的同名参数对齐）——
  --seq_len（窗长，默认 384）、--init_from（从现成 model.pt 出发，只加载权重）、--span_seed（窗口采样种子，默认 2024）。
  默认值下与此前全部 GDN run 逐位一致。评估批随窗长缩放（384 时仍是 32）。落盘的模型写后即验（同 train_ab.py）。
  另加 --accum（梯度累积微批数，默认 1 = 逐位一致）：显存放不下更大的批时用它放大每步 token 数。
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys_path = r'F:\OpenASH2605'
import sys
sys.path.insert(0, sys_path)
from baseline_fla import build_gdn, FlaLMWrapper
from ckpt_guard import assert_zip_integrity

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=160000)
ap.add_argument('--warmup', type=int, default=800)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--batch_size', type=int, default=16)
ap.add_argument('--eval_every', type=int, default=8000)
ap.add_argument('--data', type=str, default='/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
ap.add_argument('--out', type=str, default='/mnt/f/OpenASH2605/full_gdn_160k')
ap.add_argument('--save_every', type=int, default=0,
                help='中途 checkpoint：每隔多少步另存 model_step{N}.pt（0=关闭；终点仍存 model.pt）')
ap.add_argument('--seq_len', type=int, default=384,
                help='训练窗长。默认 384 = 此前全部 GDN run；长序列续训时改大（数据是扁平 token 流，窗口现切）')
ap.add_argument('--init_from', type=str, default='',
                help='从一份现成的 model.pt 出发开始一段新的训练：只加载权重，优化器 / 步数 / 采样器都从头开始')
ap.add_argument('--span_seed', type=int, default=2024,
                help='数据采样器（窗口起点）的随机种子。默认 2024 = 此前全部 run；要与另一个模型采到同一批窗口时设同一个值')
ap.add_argument('--accum', type=int, default=1,
                help='梯度累积微批数（等效 batch = batch_size × accum，每步 token 数相应放大；默认 1 = 与此前逐位一致）')
args = ap.parse_args()

DEV = 'cuda'
L = args.seq_len
torch.manual_seed(2024)
from fastdata import load_stream
stream = load_stream(args.data)
train_win = stream[:len(stream) - 200_000].unfold(0, L + 1, 1)
val_win = stream[-200_000:].unfold(0, L + 1, 1)
print('train_win', tuple(train_win.shape), 'val_win', tuple(val_win.shape), 'seq_len', L)
gen = torch.Generator().manual_seed(args.span_seed)


def crop(bs):
    while True:
        i = torch.randint(0, train_win.shape[0], (bs,), generator=gen)
        yield train_win[i].cuda()


import os
os.makedirs(args.out, exist_ok=True)

torch.manual_seed(2024)
model = FlaLMWrapper(build_gdn()).to(DEV)
n_params = sum(p.numel() for p in model.parameters())
print('[gdn] params: %s' % f'{n_params:,}')

n_win_eval = 256


@torch.no_grad()
def evaluate(bs=None):
    # 评估批随窗长等比缩放（384 时 = 32，与此前一致）；长窗下沿用 32 会是训练批的数倍
    if bs is None:
        bs = max(2, (32 * 384) // L)
    model.eval()
    n_win = min(n_win_eval, val_win.shape[0])
    stride = max(1, val_win.shape[0] // n_win)
    tot, cnt = 0.0, 0
    for s in range(0, n_win, bs):
        idx = (torch.arange(0, n_win) * stride)[s:s + bs]
        win = val_win[idx].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = model.forward_loss(win[:, :-1], win[:, 1:], fused_ce=True)
        tot += loss.item() * win[:, :-1].numel()
        cnt += win[:, :-1].numel()
    model.train()
    return tot / cnt


def save_verified(obj, path):
    # 写后即验（与 train_ab.py 同一口径）：本机出现过写入后的静默损坏，落盘的模型写完立即做全量 CRC
    torch.save(obj, path)
    assert_zip_integrity(path, os.path.basename(path))


val_at_init = None
if args.init_from:
    assert_zip_integrity(args.init_from, 'init weights')
    model.load_state_dict(torch.load(args.init_from, map_location='cpu', weights_only=True))
    print('[gdn] initialized from %s (weights only: fresh optimizer, step counter from 1)' % args.init_from)
    val_at_init = evaluate()
    print('[gdn]   val before the first step (seq_len %d): %.4f | ppl %.2f' % (L, val_at_init, math.exp(min(val_at_init, 20))))


def lr_at(step):
    if step < args.warmup:
        return args.lr * step / args.warmup
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1.0 + math.cos(math.pi * p)) * 0.9 + args.lr * 0.1


opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
it = crop(args.batch_size)
log = []
t0 = time.time()
model.train()
for step in range(1, args.steps + 1):
    lr = lr_at(step)
    for gp in opt.param_groups:
        gp['lr'] = lr
    opt.zero_grad(set_to_none=True)
    for _mi in range(args.accum):                 # 梯度累积（v5.4-LC）：每个微批的损失除以 accum 再反向
        batch = next(it)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = model.forward_loss(batch[:, :-1], batch[:, 1:], fused_ce=True)
        if args.accum == 1:
            loss.backward()
        else:
            (loss / args.accum).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 100 == 0 or step == 1:
        ms = (time.time() - t0) / 100 * 1000
        t0 = time.time()
        rec = {'step': step, 'loss': loss.item(), 'lr': lr, 'ms_per_step': ms}
        log.append(rec)
        print('[gdn] step %6d | loss %.3f | lr %.2e | %.0f ms/step' % (step, loss.item(), lr, ms))
        if step % args.eval_every == 0 or step == args.steps:
            v = evaluate()
            ppl = math.exp(v)
            rec['val'] = v            # 原字段名保留（此前的判读脚本按 'val' 读 GDN 日志）
            rec['val_loss'] = v       # 与 train_ab.py 同名，便于同一套读数代码处理两边
            print('[gdn]   >> val %.4f | ppl %.2f' % (v, ppl))
    if args.save_every and step % args.save_every == 0 and step != args.steps:
        save_verified(model.state_dict(), os.path.join(args.out, 'model_step%d.pt' % step))
        print('[gdn]   checkpoint saved: model_step%d.pt' % step, flush=True)

save_verified(model.state_dict(), os.path.join(args.out, 'model.pt'))
json.dump({'arch': 'gdn', 'params': n_params, 'steps': args.steps, 'log': log,
           'seq_len': L, 'init_from': args.init_from, 'span_seed': args.span_seed, 'accum': args.accum,
           'tokens_per_step': args.batch_size * args.accum * L, 'val_at_init': val_at_init},
          open(os.path.join(args.out, 'train_log.json'), 'w'))
print('[gdn] done -> %s' % args.out)
