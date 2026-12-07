#!/bin/bash
# run_unit_decay.sh — 只跑 test_fused_decay_ops.py（约 40 秒）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u test_fused_decay_ops.py > test_fused_decay_ops.out 2>&1
echo "unit exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_fused_decay_ops.out
