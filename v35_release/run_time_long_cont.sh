#!/bin/bash
# run_time_long_cont.sh — 长序列续训的步速与显存实测（GPU 空闲时约 3 分钟）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
if pgrep -f "train_ab.py|train_sft.py|train_grpo|train_gdn|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
wsl_venv/bin/python -u time_long_cont.py > time_long_cont.out 2>&1
echo "exit=$?"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /|_warn_once" time_long_cont.out | tail -16
