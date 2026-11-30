#!/bin/bash
# regress_and_save.sh — 重跑初始化级回归：57 个旧变体逐位不变 + 新变体 v53dms8 可构建；两者都成立才把基线更新为 58 个
cd /mnt/f/OpenASH2605
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression.out 2>&1
tail -3 init_regression.out
if grep -q "58 archs compared, 0 differ" init_regression.out && grep -q "NEW      v53dms8" init_regression.out; then
  wsl_venv/bin/python -u init_regression.py save init_baseline.json >> init_regression.out 2>&1
  echo "baseline updated:"; tail -1 init_regression.out
else
  echo "CHECK DID NOT PASS AS EXPECTED - baseline NOT updated"
fi
