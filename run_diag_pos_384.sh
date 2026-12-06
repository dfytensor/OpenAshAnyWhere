#!/bin/bash
# run_diag_pos_384.sh — 跑 diag_pos_384.py（dmk / dms 在训练长度 384 上对位置嵌入的依赖；零训练）。GPU 空闲时约 2 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
wsl_venv/bin/python -u diag_pos_384.py > diag_pos_384.out 2>&1
echo "diag_pos_384 exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' diag_pos_384.out
