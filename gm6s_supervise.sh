#!/bin/bash
# gm6s_supervise.sh — 由 Windows 侧每 2 分钟调用一次：GM-6R 链既不在运行也没结束就重新拉起。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/gm6s_status.txt
if pgrep -f "bash chain_gm6s.sh" > /dev/null; then exit 0; fi
if grep -q -E "gm6s chain DONE|gm6s chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "gm6s supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_gm6s.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_gm6s.sh" > /dev/null; then
  echo "gm6s supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "gm6s supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
