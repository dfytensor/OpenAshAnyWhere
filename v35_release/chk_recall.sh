#!/bin/bash
# chk_recall.sh [wait_seconds] — RECALL-终局链的状态：状态文件、训练进度、GPU
sleep ${1:-0}
ROOT=/mnt/e/OpenASH_loom
LOG=$ROOT/full_v53dms8_160k_wsl.log
echo "now: $(date '+%F %T')"
echo "=== chain status ==="; cat $ROOT/recall_status.txt 2>/dev/null | tail -6
if [ -f "$LOG" ]; then
  echo "=== dms8 training: last step / last val / last saves ==="
  grep -E "step +[0-9]+ \|" "$LOG" | tail -1 | cut -c1-110
  grep -F ">> val" "$LOG" | tail -1
  grep -E "checkpoint saved|resume state saved|resumed from" "$LOG" | tail -2
  grep -E "Traceback|OutOfMemoryError|Error" "$LOG" | tail -2 | cut -c1-160
fi
echo "=== GPU ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader
echo "=== procs ==="; pgrep -fa "chain_recall|train_ab.py|bench_longrange" | grep -v pgrep | cut -c1-90
echo "=== E: free ==="; df -h /mnt/e | tail -1 | awk '{print $4 " free (" $5 " used)"}'
