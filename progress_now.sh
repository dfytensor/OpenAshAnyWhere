#!/bin/bash
# progress_now.sh — 当前进度一次看全：回归收尾 / 剖析的完成标记、存活进程、产物时间
cd /mnt/f/OpenASH2605
T=/mnt/e/OpenASH_loom/optim_test
echo "=== now $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
echo "=== done markers ==="
grep -c "OPTIM INTEGRATION TEST DONE" optim_test_summary.out 2>/dev/null | sed 's/^/integration summary done lines: /'
grep -c "PROFILE LEAF DONE" profile_leaf.out 2>/dev/null | sed 's/^/leaf profile done lines: /'
echo "=== alive GPU jobs ==="
pgrep -fa "train_ab|prelaunch|test_optim|profile_leaf|lr_probe" | grep -v pgrep | cut -c1-120 || echo "(none)"
echo "=== part 3 log tail ==="
grep -E "step +[0-9]+ \||>> val|done ->|Traceback|Error" "$T/ad_a.log" 2>/dev/null | tail -4 | cut -c1-120
echo "=== artifact mtimes ==="
ls -la --time-style=+%H:%M:%S optim_test_summary.out profile_leaf.out "$T/ad_a.log" 2>&1 | cut -c24-
