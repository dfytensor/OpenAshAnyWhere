#!/bin/bash
# forensic4_diag.sh — 取证脚本为什么还没产出：进程、等待条件、直接跑 cmp_flat3
cd /mnt/f/OpenASH2605
LOG=/mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log
echo "=== processes ==="
pgrep -fa "forensic4|cmp_flat3" | grep -v pgrep | cut -c1-100 || echo "(none)"
echo "=== wait condition: 'loaded flat cache' after the INTEGRITY line? ==="
awk '/INTEGRITY FAILURE/{f=1} f' "$LOG" | grep -c "loaded flat cache"
echo "=== running cmp_flat3.sh directly now ==="
date '+%F %T'
bash cmp_flat3.sh 2>&1 | tail -40
date '+%F %T'
