#!/bin/bash
# forensic4_finish.sh — 停掉卡住的等待脚本，落盘取证产物
cd /mnt/f/OpenASH2605
for pid in $(pgrep -f "bash forensic4.sh"); do kill "$pid" 2>/dev/null && echo "stopped stuck forensic4.sh pid $pid"; done
bash cmp_flat3.sh > cmp_flat3.out 2>&1
echo "cmp_flat3.out: $(wc -l < cmp_flat3.out) lines"
head -3 cmp_flat3.out
