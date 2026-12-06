#!/bin/bash
# run_debug_tf2_path.sh — 确认第三批融合被走到（小批）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1
wsl_venv/bin/python -u debug_tf2_path.py > debug_tf2_path.out 2>&1
echo "exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' debug_tf2_path.out
