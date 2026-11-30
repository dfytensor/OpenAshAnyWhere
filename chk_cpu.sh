#!/bin/bash
# chk_cpu.sh — CPU 争用情况：init_regression 进程状态、负载、宿主侧 lean 进程
echo "now: $(date '+%F %T') | load: $(cut -d' ' -f1-3 /proc/loadavg) | nproc $(nproc)"
P=$(pgrep -f "init_regression.py" | head -1)
if [ -n "$P" ]; then
  a=$(awk '{print $14+$15}' /proc/$P/stat); sleep 5; b=$(awk '{print $14+$15}' /proc/$P/stat)
  echo "init_regression pid=$P state=$(ps -o stat= -p $P) cpu_total=$(ps -o times= -p $P)s elapsed=$(ps -o etimes= -p $P)s | cpu over 5s: $((b-a)) ticks (500 = one full core)"
  echo "threads by wchan:"; for t in /proc/$P/task/*; do cat $t/wchan 2>/dev/null; echo; done | sort | uniq -c | sort -rn | head -4
else
  echo "init_regression not running"; tail -3 /mnt/f/OpenASH2605/init_regression.out
fi
echo "steal/idle (top):"; top -bn1 | sed -n '3p'
echo "mem:"; free -g | sed -n '2p'
