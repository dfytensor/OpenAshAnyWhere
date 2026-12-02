#!/bin/bash
# launch_dsb_smoke.sh — 合并变体 v53dsb 冒烟（显存上限 0.075，与训练并行）
cd /mnt/f/OpenASH2605
SMOKE_MEM_FRAC=0.075 bash run_py.sh smoke_shift.py
