#!/bin/bash
# kill_smoke.sh — 停掉与训练争显存的冒烟进程（按 PID 精确杀，不用宽泛模式）
cd /mnt/f/OpenASH2605
for pid in $(pgrep -f "python -u smoke_shift.py"); do
  echo "killing smoke pid $pid"
  kill "$pid"
done
sleep 3
echo "remaining:"; pgrep -fa "python -u smoke_shift" || echo "(none)"
echo "=== run_py.sh ==="; cat run_py.sh
