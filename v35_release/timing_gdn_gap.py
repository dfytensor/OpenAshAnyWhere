# -*- coding: utf-8 -*-
"""timing_gdn_gap.py — 现在的 dmk（全部加速开关 + 融合 AdamW）对 GDN 基线的训练步耗时，同进程交替（约 3 分钟，GPU 空闲时跑）。
   两种口径：同每步 token 数 12288（dmk bs32，GDN bs32）与 49152（dmk bs32 × 累积 4，GDN bs64 × 累积 2）；
   另量 GDN 默认批（bs16 = 6144 token/步）作参照。两个模型都用融合 AdamW。输出写 timing_gdn_gap.out。"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
T0 = time.time()
torch.manual_seed(2024)
mk = build('v53dmk').to(DEV)
mk.train()
mk.ce_chunk = 1024
O._CE_BWD_CHUNK = 4096
mn = build('v53dmn').to(DEV)
mn.train()
mn.ce_chunk = 1024
mg = build('gdn').to(DEV)
mg.train()
print('params: dmk %s | dmn %s | GDN %s' % tuple(f'{sum(p.numel() for p in m.parameters()):,}' for m in (mk, mn, mg)))
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()


def micro(bs, off):
    win = torch.stack([stream[s:s + 385] for s in range(off, off + bs * 500, 500)]).to(DEV)
    return win[:, :-1].contiguous(), win[:, 1:].contiguous()


B = {  # 名称: (model, 微批列表)
    'GDN 12288': (mg, [micro(32, 1000)]),
    'dmk 12288': (mk, [micro(32, 900000)]),
    'dmn 12288': (mn, [micro(32, 950000)]),
    'dmk 12288 CE整块': (mk, [micro(32, 900000)], 12288),
    'dmn 12288 CE整块': (mn, [micro(32, 950000)], 12288),
    'GDN 49152': (mg, [micro(64, 2000000), micro(64, 2600000)]),
    'dmk 49152': (mk, [micro(32, 4000000), micro(32, 4600000), micro(32, 5200000), micro(32, 5800000)]),
    'dmn 49152': (mn, [micro(32, 7000000), micro(32, 7600000), micro(32, 8200000), micro(32, 8800000)]),
    'GDN 6144(默认批)': (mg, [micro(16, 8000000)]),
}
del stream
AC = torch.autocast('cuda', dtype=torch.bfloat16)
opts = {id(m): torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True) for m in (mk, mn, mg)}


def run(name, n=4):
    spec = B[name]
    m, micros = spec[0], spec[1]
    O._CE_BWD_CHUNK = spec[2] if len(spec) > 2 else 4096
    opt = opts[id(m)]
    for _ in range(n):
        opt.zero_grad(set_to_none=False)
        k = len(micros)
        for X, Y in micros:
            with AC:
                loss, _ = m.forward_loss(X, Y, fused_ce=True)
            (loss / k).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


names = list(B)
for n in names:
    run(n, 2)
torch.cuda.synchronize()
times = {n: [] for n in names}
for r in range(8):
    for n in names:
        t = time.time()
        run(n, 4)
        torch.cuda.synchronize()
        times[n].append((time.time() - t) / 4 * 1e3)
med = {n: sorted(v[1:])[3] for n, v in times.items()}
print()
print('=== 完整训练步（融合 AdamW；同进程交替 8 轮 × 4 步，第 2–8 轮中位数）===')
for n in names:
    tok = 12288 if '12288' in n else 49152 if '49152' in n else 6144
    if 'CE' in n:
        base = 'dmk 12288' if n.startswith('dmk') else 'dmn 12288'
        print('   %-20s %8.1f ms/步 | 比 4096 分块 %+.1f ms | 是 GDN 的 %.2f 倍' % (n, med[n], med[n] - med[base], med[n] / med['GDN 12288']))
        continue
    if n.startswith('dmn'):
        tok_name = n.split()[0] + ' ' + str(tok)
        print('   %-20s %8.1f ms/步 | %6.1f ns/token | 每轮 %.1f–%.1f ms | 比 dmk %+.1f ms | 是 GDN 的 %.2f 倍' % (n, med[n], med[n] * 1e6 / tok, min(times[n][1:]), max(times[n][1:]), med[n] - med['dmk %d' % tok], med[n] / med['GDN %d' % tok]))
        continue
    print('   %-20s %8.1f ms/步 | %6.1f ns/token | 每轮 %.1f–%.1f ms' % (n, med[n], med[n] * 1e6 / tok, min(times[n][1:]), max(times[n][1:])))
for tok in (12288, 49152):
    g, d = med['GDN %d' % tok], med['dmk %d' % tok]
    print('   同每步 %d token：dmk %.1f 对 GDN %.1f ms → %.2f 倍（dmk 每步多 %.0f ms）' % (tok, d, g, d / g, d - g))
print('峰值显存 %.2f GB | 总耗时 %.0fs' % (torch.cuda.max_memory_allocated() / 1e9, time.time() - T0))
print('TIMING GDN GAP DONE')
