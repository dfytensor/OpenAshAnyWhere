#!/bin/bash
# forensic4.sh — 等缓存重建完成且被续训进程校验加载后，跑第四份损坏件取证，并给出 Windows 侧哈希
cd /mnt/f/OpenASH2605
LOG=/mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log
n=0
until grep -q "loaded flat cache" <(awk '/INTEGRITY FAILURE/{f=1} f' "$LOG"); do
  n=$((n + 1)); [ $n -ge 120 ] && { echo "TIMEOUT: rebuilt cache not loaded yet"; exit 1; }
  sleep 15
done
echo "rebuilt cache loaded and verified at $(date '+%F %T')"
bash cmp_flat3.sh 2>&1 | tee cmp_flat3.out
