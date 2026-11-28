#!/bin/bash
# build_fastdata.sh — 一次性建立训练数据的 flat 缓存，并实测快速路径耗时（CPU + 磁盘，不占 GPU）
cd /mnt/f/OpenASH2605
export CUDA_VISIBLE_DEVICES=""
wsl_venv/bin/python -u -c "
import sys, time
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream, _load_index
D = '/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt'
s = load_stream(D)
print('first call: %d tokens, dtype %s, first 8 ids %s, last 8 ids %s' % (s.numel(), s.dtype, s[:8].tolist(), s[-8:].tolist()))
del s
t = time.time()
s = load_stream(D)
print('second call wall time: %.1f s | %d tokens' % (time.time() - t, s.numel()))
print('index:', {k: {kk: (vv[:16] if isinstance(vv, str) and len(vv) > 40 else vv) for kk, vv in e.items()} for k, e in _load_index().items()})
print('FASTDATA BUILD DONE')
" > fastdata_build.out 2>&1
