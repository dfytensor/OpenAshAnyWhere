#!/bin/bash
# lc_ctrl4_supervise.sh — 由 Windows 侧每 2 分钟调用：LC-C4 对照链不在运行且未完成 → 重新拉起
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/lc_ctrl4_status.txt
if pgrep -f "bash chain_lc_ctrl4.sh" > /dev/null; then exit 0; fi
if grep -q -E "lc-ctrl4 chain DONE|lc-ctrl4 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "lc-ctrl4 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_lc_ctrl4.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_lc_ctrl4.sh" > /dev/null; then
  echo "lc-ctrl4 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "lc-ctrl4 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
