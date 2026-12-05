#!/bin/bash
# run_profile_leaf.sh — 训练步的叶子 kernel 剖析（GPU 空闲时约 3 分钟）；可选参数：每类列表的行数（默认 22）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_step" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
wsl_venv/bin/python -u profile_leaf.py ${1:-22} > profile_leaf.out 2>&1
echo "exit=$?"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /|_warn_once" profile_leaf.out
