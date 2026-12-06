#!/bin/bash
# lc_ctrl_supervise.sh — 由 Windows 侧每 2 分钟调用：LC-C 对照链不在运行且未完成 → 重新拉起
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/lc_ctrl_status.txt
if pgrep -f "bash chain_lc_ctrl.sh" > /dev/null; then exit 0; fi
if grep -q -E "lc-ctrl chain DONE|lc-ctrl chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "lc-ctrl supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_lc_ctrl.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_lc_ctrl.sh" > /dev/null; then
  echo "lc-ctrl supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "lc-ctrl supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
