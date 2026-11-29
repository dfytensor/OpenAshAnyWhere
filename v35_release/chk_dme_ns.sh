#!/bin/bash
# chk_dme_ns.sh [wait_seconds] — dme_ns@40k 启动健康检查：日志尾部、显存、功耗、进程
sleep ${1:-0}
ROOT=/mnt/e/OpenASH_loom
LOG=$ROOT/full_v53dme_ns_40k_wsl.log
echo "now: $(date '+%F %T')"
cat $ROOT/dme_ns_status.txt 2>/dev/null
if [ -f "$LOG" ]; then
  grep -E "fastdata|params|anchor|step|val|done|Error|error|OutOfMemory|Traceback|INTEGRITY" "$LOG" | grep -v "anchor_loss()" | tail -6
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader
pgrep -fa "train_ab.py --arch v53dme_ns|chain_dme_ns" | grep -v pgrep | cut -c1-80
