#!/bin/bash
# diag_dms_start.sh — dms 160k 阶段起步诊断：原始日志尾部、进程 CPU 状态、GPU、E: 盘读取速度
cd /mnt/f/OpenASH2605
LOG=/mnt/e/OpenASH_loom/full_v53dms_160k_wsl.log
echo "now: $(date '+%F %T') | log bytes: $(stat -c %s "$LOG" 2>/dev/null) | log mtime: $(stat -c %y "$LOG" 2>/dev/null | cut -c1-19)"
echo "=== raw log tail (filtered) ==="
grep -v -i -E 'warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /' "$LOG" 2>/dev/null | tail -15 | cut -c1-220
P=$(pgrep -f "train_ab.py --arch v53dms" | head -1)
echo "=== process $P (pid etimes times pcpu pmem nlwp stat) ==="
ps -o pid,etimes,times,pcpu,pmem,nlwp,stat -p "$P" | tail -1
echo "=== top threads ==="; top -b -H -n 1 -p "$P" 2>/dev/null | tail -n +7 | head -4 | cut -c1-90
echo "=== wchan / state of main thread ==="; cat /proc/$P/wchan 2>/dev/null; echo; grep -E "State|VmRSS|Threads" /proc/$P/status 2>/dev/null
echo "=== open files on /mnt/e (count) ==="; ls -l /proc/$P/fd 2>/dev/null | grep -c "/mnt/e"
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
echo "=== E: read speed test (64MB from the fastdata file) ==="
dd if=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt of=/dev/null bs=1M count=64 2>&1 | tail -1
echo "=== memory ==="; free -g | head -2
