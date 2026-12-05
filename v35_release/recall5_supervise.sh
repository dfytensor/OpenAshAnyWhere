#!/bin/bash
# recall5_supervise.sh — 由 Windows 侧每 5 分钟调用：RECALL-5 链不在运行且未完成 → 重新拉起（自动续训）
#   拉起后等 4 秒再退出，并记录链是否存活（教训：会话立刻结束时后台进程会在 exec 之前被清掉）
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/recall5_status.txt
if pgrep -f "bash chain_recall5.sh" > /dev/null; then exit 0; fi
if grep -q -E "recall5 chain DONE|recall5 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "recall5 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_recall5.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_recall5.sh" > /dev/null; then
  echo "recall5 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "recall5 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
