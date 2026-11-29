#!/bin/bash
# chk_scale.sh [wait_seconds] — SCALE-终局链的状态：状态文件、GDN 阶段、dms 阶段、GPU
sleep ${1:-0}
ROOT=/mnt/e/OpenASH_loom
echo "now: $(date '+%F %T')"
echo "=== chain status ==="; cat $ROOT/scale4_status.txt 2>/dev/null
for tag in gdn_320k v53dms_160k; do
  LOG=$ROOT/full_${tag}_wsl.log
  if [ -f "$LOG" ]; then
    echo "=== $tag: last step line / last val / last checkpoint ==="
    grep -E "step +[0-9]+ \|" "$LOG" | tail -1 | cut -c1-110
    grep -F ">> val" "$LOG" | tail -1
    grep -F "checkpoint saved" "$LOG" | tail -1
    grep -E "Traceback|OutOfMemoryError|INTEGRITY" "$LOG" | tail -1
  fi
done
echo "=== GPU ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader
echo "=== procs ==="; pgrep -fa "chain_scale4|train_ab.py|train_gdn160k|bench_longrange" | grep -v pgrep | cut -c1-90
echo "=== E: free ==="; df -h /mnt/e | tail -1 | awk '{print $4 " free (" $5 " used)"}'
