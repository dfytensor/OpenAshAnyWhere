#!/bin/bash
# run_probe_grad_determinism.sh — 位置码本梯度确定性探测（GPU 空闲时约 2 分钟）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
bash run_py.sh probe_grad_determinism.py
