#!/bin/bash
# run_test_dmuon_single.sh — DMuonSingle 的正确性与开销测试（GPU 空闲时约 3 分钟）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
bash run_py.sh test_dmuon_single.py
