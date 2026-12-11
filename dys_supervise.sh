#!/bin/bash
# dys_supervise.sh — 由 Windows 侧每 2 分钟调用一次：dyR 链既不在运行也没结束（WSL 被拆等情况）就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/dys_status.txt
if pgrep -f "bash chain_dys.sh" > /dev/null; then exit 0; fi
if grep -q -E "dys chain DONE|dys chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "dys supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_dys.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_dys.sh" > /dev/null; then
  echo "dys supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "dys supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
