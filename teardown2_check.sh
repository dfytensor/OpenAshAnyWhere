#!/bin/bash
# teardown2_check.sh — 第二次拆机：第 3 段训练跑到了哪一步；E: 上各产物是否完好
cd /mnt/f/OpenASH2605
T=/mnt/e/OpenASH_loom/optim_test
echo "=== now $(date '+%F %T') ==="
echo "=== ad_a.log (case 2) ==="
ls -la --time-style=+%H:%M:%S "$T/ad_a.log" | cut -c24-
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /" "$T/ad_a.log" | tail -8 | cut -c1-140
echo "=== run dirs with mtimes ==="
ls -la --time-style=+%H:%M:%S "$T" | awk 'NR>1 {print $6, $7}' | sort | tail -16
echo "=== other WSL-side artifacts from the commit script ==="
ls -la --time-style=+%H:%M:%S init_baseline.json init_regression_save62.out 2>&1 | cut -c24-
git -c core.autocrlf=true status --short 2>/dev/null | grep -v '^??' | head -30
