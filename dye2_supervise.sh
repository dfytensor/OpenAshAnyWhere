#!/bin/bash
# dye2_supervise.sh — 由 Windows 侧每 2 分钟调用一次：dye2 链既不在运行也没结束（WSL 被拆等情况）就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/dye2_status.txt
if pgrep -f "bash chain_dye2.sh" > /dev/null; then exit 0; fi
if grep -q -E "dye2 chain DONE|dye2 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "dye2 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_dye2.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_dye2.sh" > /dev/null; then
  echo "dye2 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "dye2 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
