#!/bin/bash
# rebuild_fastdata.sh — 从 F: 源 zip（全量 CRC）重建 flat 缓存到独立目录 fastdata_rebuild；不覆盖现有（已损坏的）文件
cd /mnt/f/OpenASH2605
export FASTDATA_DIR=/mnt/e/OpenASH_loom/fastdata_rebuild
mkdir -p "$FASTDATA_DIR"
wsl_venv/bin/python -u -c "
import sys
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream
s = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
print('rebuilt stream:', s.numel(), s.dtype, '| first 8 ids', s[:8].tolist(), '| last 8 ids', s[-8:].tolist())
" > fastdata_rebuild.out 2>&1
echo "rebuild exit=$? $(date '+%F %T')" >> fastdata_rebuild.out
