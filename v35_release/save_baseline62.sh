#!/bin/bash
# save_baseline62.sh — 初始化基线更新为 62 个变体（先确认 62 个 0 变化再保存）；幂等
cd /mnt/f/OpenASH2605
if [ -s init_regression_save62.out ] && grep -q "baseline saved: 62 archs" init_regression_save62.out && grep -q '"v53dmp"' init_baseline.json; then
  echo "baseline already 62 archs: $(tail -1 init_regression_save62.out)"; exit 0
fi
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_check62.out 2>&1
if grep -q "62 archs compared, 0 differ" init_regression_check62.out; then
  wsl_venv/bin/python -u init_regression.py save init_baseline.json > init_regression_save62.out 2>&1
  tail -1 init_regression_save62.out
  ls -la --time-style=+%H:%M:%S init_baseline.json | cut -c24-
else
  echo "CHECK DID NOT SHOW 62/0 - baseline NOT updated"; tail -3 init_regression_check62.out
fi
