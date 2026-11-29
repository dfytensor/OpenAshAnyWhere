#!/bin/bash
# chk_speed.sh — 速度实验后台进程的现状：状态文件、输出尾部、进程、GPU 占用
cd /mnt/f/OpenASH2605
echo "now: $(date '+%F %T')"
echo "=== status ==="; cat speed_bench.status 2>/dev/null
echo "=== speed_bench.out mtime: $(stat -c '%y' speed_bench.out 2>/dev/null) | lines: $(wc -l < speed_bench.out) ==="
echo "=== speed_bench.out (filtered, last 25) ==="
grep -v -i -E "warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /|_warn_once" speed_bench.out | tail -25 | cut -c1-220
echo "=== procs ==="; pgrep -fa "speed_bench|run_speed" | grep -v pgrep | cut -c1-90
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
P=$(pgrep -f "speed_bench.py" | head -1)
[ -n "$P" ] && echo "=== speed_bench.py process (pid etimes times pcpu nlwp comm) ===" && ps -o pid,etimes,times,pcpu,nlwp,comm -p "$P" | tail -1
echo "=== gpu 5s sample (sm% mem% W mclk pclk) ==="; nvidia-smi dmon -s pu -c 5 2>/dev/null | tail -5
