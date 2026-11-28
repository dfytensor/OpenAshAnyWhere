#!/bin/bash
# res_usage.sh — 训练资源利用率快照：显存/功耗/时钟/降频原因 + 10 秒采样 + 训练进程 CPU 占用
ROOT=/mnt/e/OpenASH_loom
LOG=$ROOT/full_v53dn_80k_wsl.log
echo "now: $(date '+%F %T')"
echo "=== 训练日志最近 3 行 ==="
grep -E "step|val|done|rror" "$LOG" 2>/dev/null | tail -3
echo "=== GPU ==="
nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,clocks.sm,clocks.max.sm,clocks.mem,clocks_throttle_reasons.active,temperature.gpu --format=csv
echo "=== 10 秒采样（每秒：sm 利用率 / 显存带宽利用 / 功耗 W / sm 时钟 MHz）==="
nvidia-smi dmon -s puc -c 10 2>/dev/null | awk 'NR<=2 || NR>2 {print}' | cut -c1-90
echo "=== 训练进程 CPU 占用（top，3 秒）==="
P=$(pgrep -f "train_ab.py --arch v53dn" | head -1)
echo "pid=$P nproc=$(nproc -conf 2>/dev/null || echo ?)"
top -b -n 2 -d 1.5 -p "$P" 2>/dev/null | tail -2
