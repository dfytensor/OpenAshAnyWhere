#!/bin/bash
# run_profile_state_cost2.sh — profile_state_cost.py 的续篇（只重做 FLA 单独计时与矩阵乘按形状记账）。输出写 profile_state_cost2.out。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
wsl_venv/bin/python -u profile_state_cost2.py > profile_state_cost2.out 2>&1
echo "exit=$?" >> profile_state_cost2.out
