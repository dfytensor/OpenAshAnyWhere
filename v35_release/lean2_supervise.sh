#!/bin/bash
# lean2_supervise.sh — 由 Windows 侧每 2 分钟调用一次：LEAN-2 链既不在运行也没结束（WSL 被拆等情况）就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/lean2_status.txt
if pgrep -f "bash chain_lean2.sh" > /dev/null; then exit 0; fi
if grep -q -E "lean2 chain DONE|lean2 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "lean2 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_lean2.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_lean2.sh" > /dev/null; then
  echo "lean2 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "lean2 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
