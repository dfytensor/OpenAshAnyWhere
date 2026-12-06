#!/bin/bash
# run_profile_state_cost.sh — 只读诊断：状态大小与训练耗时的关系（见 profile_state_cost.py 头注）。输出写 profile_state_cost.out。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
wsl_venv/bin/python -u profile_state_cost.py > profile_state_cost.out 2>&1
echo "exit=$?" >> profile_state_cost.out
