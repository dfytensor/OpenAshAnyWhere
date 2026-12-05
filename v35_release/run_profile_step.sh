#!/bin/bash
# run_profile_step.sh — v53dmp 训练步剖析（GPU 空闲时约 2–3 分钟）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
wsl_venv/bin/python -u profile_step.py > profile_step.out 2>&1
echo "exit=$?"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /" profile_step.out
