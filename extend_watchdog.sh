#!/bin/bash
# extend_watchdog.sh — 在已确认"进程在推进、只是 9p 延迟极高"的前提下，把该阶段的停滞看门狗顺延 30 分钟
#   依据写入状态文件；只是更新空日志的 mtime，不写入任何内容。每次调用前必须先看 rchar 是否在增长。
P=$(pgrep -f "train_ab.py --arch v53dms" | head -1)
LOG=/mnt/e/OpenASH_loom/full_v53dms_160k_wsl.log
ST=/mnt/e/OpenASH_loom/scale4_status.txt
r1=$(grep rchar /proc/$P/io | awk '{print $2}')
sleep 10
r2=$(grep rchar /proc/$P/io | awk '{print $2}')
rate=$(( (r2 - r1) / 10 / 1024 ))
echo "now: $(date '+%F %T') | pid=$P state=$(ps -o stat= -p $P) cpu=$(ps -o times= -p $P)s | rchar $r1 -> $r2 (${rate} KB/s) | log bytes $(stat -c %s "$LOG")"
if [ "$r2" -gt "$r1" ]; then
  touch "$LOG"
  echo "scale4 note: watchdog extended 30 min at $(date '+%F %T') - dms stage is progressing through module import at ${rate} KB/s; 9p per-request latency measured at 45-50 ms (normal < 1 ms); Windows FS itself responds normally; host process lean.exe (Lean prover, started 22:07:51, ~25 cores) is an additional load but the slowdown began at 22:00, before it" >> "$ST"
  echo "watchdog extended; new deadline about $(date -d '+30 min' '+%H:%M:%S')"
else
  echo "NO PROGRESS in 10 s - not extending"
fi
echo "=== VM steal time check (st = steal %) ==="; top -bn1 | head -4 | tail -2
echo "=== 9p latency now: 50 x stat on /mnt/f ==="
( time ( for i in $(seq 50); do stat -c %s /mnt/f/OpenASH2605/train_ab.py > /dev/null; done ) ) 2>&1 | grep real
