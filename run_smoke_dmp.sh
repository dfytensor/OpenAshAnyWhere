#!/bin/bash
# run_smoke_dmp.sh — v53dmp 冒烟（GPU 空闲）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
bash run_py.sh smoke_dmp.py
echo "=== init regression (62 archs) ==="
tail -3 init_regression_dmp.out
