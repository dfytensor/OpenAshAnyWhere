#!/bin/bash
# gm6_supervise.sh — 由 Windows 侧每 2 分钟调用一次：GM-6 链既不在运行也没结束就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/gm6_status.txt
if pgrep -f "bash chain_gm6.sh" > /dev/null; then exit 0; fi
if grep -q -E "gm6 chain DONE|gm6 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "gm6 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_gm6.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_gm6.sh" > /dev/null; then
  echo "gm6 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "gm6 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
