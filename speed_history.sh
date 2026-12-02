#!/bin/bash
# speed_history.sh — 训练步速随步数的变化（每 100 步一行），定位变慢的起点
cd /mnt/f/OpenASH2605
LOG=/mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log
echo "=== ms/step by step (every 100 up to 2000, then every 200) ==="
grep -E "step +[0-9]+ \|" "$LOG" | awk '{st=$3; ms=$11; if (st<=2000 || st%200==0) printf "%s:%s  ", st, ms} END {print ""}'
echo "=== non-step lines (events) ==="
grep -v -E "step +[0-9]+ \||anchor_loss|^\[v53dmk\] step" "$LOG" | grep -E "^\[|fastdata|resume|anchor\]" | tail -12
echo "=== Windows-side: GPU dedicated vs shared memory ==="
