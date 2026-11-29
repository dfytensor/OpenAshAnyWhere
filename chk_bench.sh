#!/bin/bash
# chk_bench.sh — 诊断 bench 进程是在爬行还是在正常计算：功耗/利用率采样、进程 CPU 时间增长、日志文件增长
cd /mnt/f/OpenASH2605
echo "now: $(date '+%F %T')"
P=$(pgrep -f "bench_longrange.py" | head -1)
echo "bench pid=$P"
if [ -n "$P" ]; then
  a=$(awk '{print $14+$15}' /proc/$P/stat); s1=$(stat -c %s probe_dme_ns_bench.out)
  nvidia-smi dmon -s puc -c 8 2>/dev/null | cut -c1-80
  b=$(awk '{print $14+$15}' /proc/$P/stat); s2=$(stat -c %s probe_dme_ns_bench.out)
  echo "CPU ticks over ~8s: $((b-a)) (100 ticks = one full core-second) | log bytes: $s1 -> $s2"
  ps -o pid,etimes,times,pcpu,nlwp,stat -p "$P" | tail -1
  echo "threads with highest CPU (top 3):"; top -b -H -n 1 -p "$P" 2>/dev/null | tail -n +7 | head -4 | cut -c1-90
fi
echo "=== gpu memory ==="; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "=== other GPU users (python/train processes) ==="; pgrep -fa "python|train_ab" | grep -v -E "pgrep|bench_longrange" | cut -c1-80
