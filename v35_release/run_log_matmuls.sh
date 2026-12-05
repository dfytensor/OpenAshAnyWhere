#!/bin/bash
# run_log_matmuls.sh — 一步训练里的矩阵乘调用统计（小批量；显存约 2 GB；有意不设"GPU 忙则拒绝"的门）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u log_matmuls.py ${1:-2} ${2:-v53dmp} > log_matmuls.out 2>&1
echo "exit=$? -> log_matmuls.out"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /|_warn_once" log_matmuls.out
