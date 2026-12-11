#!/bin/bash
# dyi_supervise.sh — 由 Windows 侧每 2 分钟调用一次：dyi 链既不在运行也没结束（WSL 被拆等情况）就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/dyi_status.txt
if pgrep -f "bash chain_dyi.sh" > /dev/null; then exit 0; fi
if grep -q -E "dyi chain DONE|dyi chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "dyi supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_dyi.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_dyi.sh" > /dev/null; then
  echo "dyi supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "dyi supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
