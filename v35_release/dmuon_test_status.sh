#!/bin/bash
# dmuon_test_status.sh — 后台的 DMuonSingle 测试是不是卡住了：输出文件的更新时间、进程状态（CPU / 运行时长 / 在等什么）
cd /mnt/f/OpenASH2605
echo "=== now $(date '+%F %T') ==="
echo "=== test_dmuon_single.out (mtime / size) ==="
ls -la --time-style=+%F_%T test_dmuon_single.out | cut -c24-
echo "--- content (filtered) ---"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /" test_dmuon_single.out | tail -12
echo "=== processes ==="
ps -eo pid,etime,pcpu,stat,args | grep -E "test_dmuon_single|run_test_dmuon|run_py.sh" | grep -v grep | cut -c1-150
echo "=== wchan / threads of the python process ==="
for pid in $(pgrep -f "python -u test_dmuon_single.py"); do
  echo "pid $pid wchan: $(cat /proc/$pid/wchan 2>/dev/null) | threads: $(ls /proc/$pid/task 2>/dev/null | wc -l)"
  cat /proc/$pid/status 2>/dev/null | grep -E "State|VmRSS|Threads"
done
echo "=== gpu ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | head -3
