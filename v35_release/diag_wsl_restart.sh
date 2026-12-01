#!/bin/bash
# diag_wsl_restart.sh — 判断是 WSL/宿主机重启还是单个进程崩溃：VM 启动时间、dmesg 首尾、训练日志最后写入时间
echo "now: $(date '+%F %T')"
echo "=== WSL VM uptime ==="; uptime -s; uptime
echo "=== dmesg first/last lines ==="; dmesg 2>/dev/null | head -2 | cut -c1-120; echo "..."; dmesg 2>/dev/null | tail -4 | cut -c1-160
LOG=/mnt/e/OpenASH_loom/full_v53dms8_160k_wsl.log
echo "=== training log: last write $(stat -c %y "$LOG" | cut -c1-19) | bytes $(stat -c %s "$LOG") ==="
echo "=== last 12 meaningful lines ==="
grep -v -i -E 'warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /|\^~|note:|resume state saved' "$LOG" | tail -12 | cut -c1-200
echo "=== resume state on disk ==="; ls -la --time-style=+%F_%T /mnt/e/OpenASH_loom/full_v53dms8_160k/ | tail -n +2 | cut -c1-120
echo "=== 9p latency (20 stat) ==="; ( time ( for i in $(seq 20); do stat -c %s /mnt/f/OpenASH2605/train_ab.py > /dev/null; done ) ) 2>&1 | grep real
echo "=== GPU ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
