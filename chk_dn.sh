#!/bin/bash
# chk_dn.sh [wait_seconds] — dn@80k 启动健康检查：显存总量、步速、功耗
sleep ${1:-0}
ROOT=/mnt/e/OpenASH_loom
echo "now: $(date '+%F %T')"
cat $ROOT/dn_status.txt 2>/dev/null
LOG=$ROOT/full_v53dn_80k_wsl.log
if [ -f "$LOG" ]; then
  grep -E "params|anchor|step|val|done|Error|error|OutOfMemory" "$LOG" | tail -5
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
pgrep -fa "train_ab.py|chain_dn" | grep -v pgrep | cut -c1-80
