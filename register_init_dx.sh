#!/bin/bash
# register_init_dx.sh — 把 v53dx 登记进初始化哈希基线（只在 CPU 上构造模型，不占 GPU）。先存后验：存完立刻再比对一次，应为 64 个变体 0 变化。
cd /mnt/f/OpenASH2605
export CUDA_VISIBLE_DEVICES=''
wsl_venv/bin/python -u init_regression.py save init_baseline.json 2>&1 | grep -v -E 'Warning|_cpu_device_warning'
wsl_venv/bin/python -u init_regression.py check init_baseline.json 2>&1 | grep -v -E 'Warning|_cpu_device_warning'
git -c core.autocrlf=true diff --stat --ignore-cr-at-eol HEAD -- init_baseline.json 2>/dev/null | tail -1
