#!/bin/bash
# cm3_supervise.sh — 由 Windows 侧每 2 分钟调用一次：cm3 链既不在运行也没结束就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/cm3_status.txt
if pgrep -f "bash chain_cm3_moe.sh" > /dev/null; then exit 0; fi
if grep -q -E "cm3 chain DONE|cm3 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "cm3 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_cm3_moe.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_cm3_moe.sh" > /dev/null; then
  echo "cm3 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "cm3 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
