#!/bin/bash
# after_restart_check.sh — 重启后的状态：续训加载、缓存重建、步速；损坏件取证（与重建后的新件逐字节比对）
cd /mnt/f/OpenASH2605
LOG=/mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log
echo "=== status ==="
tail -5 /mnt/e/OpenASH_loom/recall3_status.txt
echo "=== log since the kill (filtered) ==="
awk '/attempt 1 exit=143/{f=1} f' /mnt/e/OpenASH_loom/recall3_status.txt > /dev/null
grep -n -E "INTEGRITY|building|built flat|loaded flat|resumed|step +[0-9]+ \||>> val|Traceback|Error" "$LOG" | tail -14 | cut -c1-200
echo "=== fastdata dir ==="
ls -la --time-style=full-iso /mnt/e/OpenASH_loom/fastdata/ | cut -c1-140
echo "=== resume file ==="
ls -la --time-style=full-iso /mnt/e/OpenASH_loom/full_v53dmk_160k/ | cut -c1-140
