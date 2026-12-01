#!/bin/bash
# launch_shift2.sh — 移位写入（含查询绑定）冒烟 → 数据缓存自动隔离与重建 → 初始化回归（后台）
cd /mnt/f/OpenASH2605
bash run_py.sh smoke_shift.py
echo "=== flat cache: quarantine + rebuild from the CRC-verified source ==="
wsl_venv/bin/python -u -c "
import sys
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream
s = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
print('cache ok:', s.numel(), s.dtype, '| first 8', s[:8].tolist())
" > fastdata_rebuild2.out 2>&1
echo "rebuild exit=$?"
grep -v -i -E 'warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /' fastdata_rebuild2.out | tail -5
nohup bash -c 'wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression.out 2>&1' > /dev/null 2>&1 &
echo "init regression started in background"
