#!/bin/bash
# save_init_baseline.sh — 把初始化基线更新为 60 个变体（含 v53dsk / v53dmk）；先确认 58 个旧变体 0 变化再保存
cd /mnt/f/OpenASH2605
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_check60.out 2>&1
if grep -q "60 archs compared, 0 differ" init_regression_check60.out; then
  wsl_venv/bin/python -u init_regression.py save init_baseline.json > init_regression_save60.out 2>&1
  tail -1 init_regression_save60.out
else
  echo "CHECK DID NOT SHOW 60/0 - baseline NOT updated"; tail -3 init_regression_check60.out
fi
