#!/bin/bash
# run_profile_dy.sh — 精简版 dy 的一步训练热点表（profile_hot_ops.py 以 HOT_ARCH=v53dy HOT_FUSED=1 运行；GPU 空闲时约 3 分钟）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
HOT_ARCH=${1:-v53dy} HOT_FUSED=1 HOT_ROWS=${2:-60} wsl_venv/bin/python -u profile_hot_ops.py > profile_dy.out 2>&1
echo "profile_dy exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' profile_dy.out | head -3
