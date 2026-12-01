#!/bin/bash
# launch_shift_checks.sh — 移位写入改动的两层回归：初始化哈希（后台）+ 新变体冒烟（前台）
cd /mnt/f/OpenASH2605
nohup bash -c 'wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression.out 2>&1' > /dev/null 2>&1 &
bash run_py.sh smoke_shift.py
