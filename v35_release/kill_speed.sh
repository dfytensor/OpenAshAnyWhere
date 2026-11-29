#!/bin/bash
# kill_speed.sh — 停掉速度实验的后台进程，为 dme_ns@40k 让出 GPU；部分日志留档，状态文件写明原因
cd /mnt/f/OpenASH2605
cp speed_bench.out speed_bench_compile_partial.out 2>/dev/null
pkill -f "speed_bench.py"; pkill -f "run_speed_bench.sh"; pkill -f "run_speed4.sh"
sleep 4
echo "compile rerun KILLED $(date '+%F %T') to free the GPU for dme_ns@40k (still compiling after about 4 min; partial log: speed_bench_compile_partial.out)" >> speed_bench.status
echo "run_speed4 done (killed) $(date '+%F %T')" >> speed_bench.status
echo "=== remaining procs ==="; pgrep -fa "speed_bench|run_speed" | grep -v pgrep | cut -c1-80
echo "=== gpu after kill ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
