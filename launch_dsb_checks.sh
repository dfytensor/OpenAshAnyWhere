#!/bin/bash
# launch_dsb_checks.sh — 合并变体 v53dsb：冒烟（显存上限 0.075，与训练并行）→ 初始化哈希回归（后台）
cd /mnt/f/OpenASH2605
SMOKE_MEM_FRAC=0.075 bash run_py.sh smoke_shift.py
nohup bash -c 'wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_dsb.out 2>&1' > /dev/null 2>&1 &
sleep 2
echo "init regression started in background: $(pgrep -fa 'init_regression.py' | grep -v pgrep | cut -c1-80)"
