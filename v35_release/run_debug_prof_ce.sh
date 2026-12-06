#!/bin/bash
# run_debug_prof_ce.sh — 大批下核对交叉熵前向的 mm 事件数与 kernel 时长口径。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
wsl_venv/bin/python -u debug_prof_ce.py > debug_prof_ce.out 2>&1
echo "exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' debug_prof_ce.out
