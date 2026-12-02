#!/bin/bash
# launch_recall2.sh — 发射 RECALL-2 筛选链（dsk@80k → dmk@80k → bench → 判读）
cd /mnt/f/OpenASH2605
nohup bash chain_recall2.sh > /dev/null 2>&1 &
sleep 3
pgrep -fa "chain_recall2" | grep -v pgrep | cut -c1-60
tail -2 /mnt/e/OpenASH_loom/recall2_status.txt | cut -c1-140
