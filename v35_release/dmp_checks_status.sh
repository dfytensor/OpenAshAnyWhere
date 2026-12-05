#!/bin/bash
# dmp_checks_status.sh — v53dmp 发射前检查的实际状态（从输出文件读，不靠管道）
cd /mnt/f/OpenASH2605
echo "=== now $(date '+%F %T') ==="
echo "=== law-5 regression output (mtime + result lines) ==="
ls -la --time-style=+%F_%T regress_shift_decode.out | cut -c30-
grep -E "BITWISE|DIFFERS|REGRESSION \(|peak" regress_shift_decode.out
echo "=== init hash regression ==="
ls -la --time-style=+%F_%T init_regression_dmp.out 2>&1 | cut -c30-
tail -4 init_regression_dmp.out 2>/dev/null
echo "--- running? ---"
pgrep -fa "init_regression.py" | grep -v pgrep | cut -c1-80 || echo "(not running)"
echo "=== gpu ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
