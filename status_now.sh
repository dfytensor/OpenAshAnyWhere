#!/bin/bash
# status_now.sh — RECALL-3 / RECALL-4 当前状态（一次看全）
cd /mnt/f/OpenASH2605
echo "=== now $(date '+%F %T') ==="
echo "=== recall3 status ==="
tail -6 /mnt/e/OpenASH_loom/recall3_status.txt
echo "=== dmk@160k: val lines ==="
grep -E ">> val" /mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log | awk '{printf "%s ", $NF} END {print ""}'
echo "=== last 3 step lines ==="
grep -E "step +[0-9]+ \|" /mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log | tail -3 | cut -c1-90
echo "=== events (resume saves / integrity / errors) ==="
grep -E "INTEGRITY|resumed from|Traceback|Error|resume state saved" /mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log | tail -4 | cut -c1-120
echo "=== recall4 status ==="
tail -3 /mnt/e/OpenASH_loom/recall4_status.txt
echo "=== processes ==="
pgrep -fa "chain_recall|train_ab.py" | grep -v pgrep | cut -c1-80
echo "=== verdict / bench outputs ==="
ls -la verdict_recall3.out probe_recall3_bench.run test_dmk_decode.run 2>/dev/null | cut -c1-100
[ -f verdict_recall3.out ] && cat verdict_recall3.out
