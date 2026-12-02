#!/bin/bash
# launch_recall3.sh — 发射 RECALL-3 终局链（dmk@160k → bench → 判读 → 解码测试）
cd /mnt/f/OpenASH2605
nohup bash chain_recall3.sh > /dev/null 2>&1 &
sleep 3
pgrep -fa "chain_recall3" | grep -v pgrep | cut -c1-60
tail -2 /mnt/e/OpenASH_loom/recall3_status.txt | cut -c1-140
