#!/bin/bash
# diag_dms_io.sh — dms 进程在读写什么、速度多少：fd 列表、/proc io 两次采样、各线程等待点
P=$(pgrep -f "train_ab.py --arch v53dms" | head -1)
echo "now: $(date '+%F %T') | pid=$P | state=$(ps -o stat= -p $P) | cpu=$(ps -o times= -p $P)s | rss=$(ps -o rss= -p $P)kB"
echo "=== open files (regular files only) ==="
ls -l /proc/$P/fd 2>/dev/null | grep -E "/mnt/|\.so|\.py" | awk '{print $NF}' | sort | uniq -c | sort -rn | head -8
echo "=== io sample 1 ==="; cat /proc/$P/io 2>/dev/null | grep -E "rchar|wchar|read_bytes|write_bytes"
sleep 6
echo "=== io sample 2 (6 s later) ==="; cat /proc/$P/io 2>/dev/null | grep -E "rchar|wchar|read_bytes|write_bytes"
echo "=== thread wait channels (count by wchan) ==="
for t in /proc/$P/task/*; do cat $t/wchan 2>/dev/null; echo; done | sort | uniq -c | sort -rn | head -6
echo "=== log bytes: $(stat -c %s /mnt/e/OpenASH_loom/full_v53dms_160k_wsl.log) | gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader)"
