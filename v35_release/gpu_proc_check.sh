#!/bin/bash
# gpu_proc_check.sh — 训练进程的显存占用与步速最新趋势
cd /mnt/f/OpenASH2605
echo "=== latest ms/step ==="
grep -E "step +[0-9]+ \|" /mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log | tail -6 | awk '{printf "%s:%s  ", $3, $11} END {print ""}'
echo "=== per-process GPU memory (WSL view) ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>&1 | head -5
echo "=== training process CPU% / RSS ==="
ps -o pid,pcpu,pmem,rss,etime,stat -p 509 2>/dev/null
echo "=== load average / top CPU consumers ==="
cat /proc/loadavg
ps -eo pcpu,pid,args --sort=-pcpu | head -6 | cut -c1-120
