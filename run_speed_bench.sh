#!/bin/bash
# run_speed_bench.sh [mode ...] — 训练步速提速实验（仅 GPU 空闲时；脚本自带守卫）。输出 speed_bench.out
cd /mnt/f/OpenASH2605
wsl_venv/bin/python -u speed_bench.py "$@" > speed_bench.out 2>&1
echo "speed_bench exit=$?" >> speed_bench.out
