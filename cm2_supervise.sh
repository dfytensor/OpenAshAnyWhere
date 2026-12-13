#!/bin/bash
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/cm2_status.txt
if pgrep -f "bash chain_cm2_moe.sh" > /dev/null; then exit 0; fi
if grep -q -E "cm2 chain DONE|cm2 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "cm2 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_cm2_moe.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_cm2_moe.sh" > /dev/null; then
  echo "cm2 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "cm2 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
