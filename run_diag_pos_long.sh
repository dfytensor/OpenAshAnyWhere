#!/bin/bash
# run_diag_pos_long.sh — 长上下文分位置损失诊断（GPU 空闲时；约 3 分钟）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
wsl_venv/bin/python -u diag_pos_long.py > diag_pos_long.out 2>&1
echo "exit=$?"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /" diag_pos_long.out | tail -24
