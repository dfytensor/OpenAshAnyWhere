#!/bin/bash
# run_smoke_dms8.sh — v53dms8 冒烟测试（GPU 空闲时运行）；输出 smoke_dms8.out
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u smoke_dms8.py > smoke_dms8.out 2>&1
echo "exit=$?"
