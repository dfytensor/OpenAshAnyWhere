#!/bin/bash
# run_diag_mem_decay_ablate.sh — 永久转移表累积的零训练消融（GPU 空闲时；约 2 分钟）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
wsl_venv/bin/python -u diag_mem_decay_ablate.py > diag_mem_decay_ablate.out 2>&1
echo "exit=$?"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /" diag_mem_decay_ablate.out | tail -10
