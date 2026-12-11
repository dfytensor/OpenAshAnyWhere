#!/bin/bash
# dy4_supervise.sh — 由 Windows 侧每 2 分钟调用一次：dy4 链既不在运行也没结束（WSL 被拆等情况）就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/dy4_status.txt
if pgrep -f "bash chain_dy4.sh" > /dev/null; then exit 0; fi
if grep -q -E "dy4 chain DONE|dy4 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "dy4 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_dy4.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_dy4.sh" > /dev/null; then
  echo "dy4 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "dy4 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
