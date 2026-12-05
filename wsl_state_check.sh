#!/bin/bash
# wsl_state_check.sh — WSL 是否又被拆：开机时长、存活进程、提交脚本留下的文件
cd /mnt/f/OpenASH2605
echo "=== now $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
echo "=== GPU jobs / chains alive ==="
pgrep -fa "train_ab|prelaunch|test_optim|profile_|lr_probe|init_regression" | grep -v pgrep | cut -c1-110 || echo "(none)"
echo "=== files from the commit script ==="
ls -la --time-style=+%H:%M:%S init_regression_check62.out init_regression_save62.out 2>&1 | cut -c24-
tail -2 init_regression_check62.out 2>/dev/null
echo "=== git: staged / modified (tracked) ==="
git status --short | grep -v '^??' | head -12
echo "=== last commit ==="
git log --oneline -1 | cut -c1-90
echo "=== /root/dmuon_pkg still there? ==="
ls /root/dmuon_pkg 2>&1 | head -3
