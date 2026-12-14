#!/bin/bash
# ufw_supervise.sh <name> — 由 Windows 侧每 2 分钟调用：该名字的 UFW 链既不在运行也没结束就重新拉起。
cd /mnt/f/OpenASH2605
NAME="$1"
ST=/mnt/e/OpenASH_loom/${NAME}_status.txt
if pgrep -f "bash chain_ufw.sh $NAME" > /dev/null; then exit 0; fi
if grep -q -E "$NAME chain DONE|$NAME chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "$NAME supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash "$NAME.chain_args.sh" > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_ufw.sh $NAME" > /dev/null; then
  echo "$NAME supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "$NAME supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
