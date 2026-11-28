#!/bin/bash
# res_usage2.sh — 训练稳定期的资源利用率实测：瞬时步速 + 10 秒 GPU 采样 + 训练进程 CPU 占用
ROOT=/mnt/e/OpenASH_loom
LOG=$ROOT/full_v53dn_80k_wsl.log
echo "now: $(date '+%F %T')"
s1=$(grep -oE "step +[0-9]+ \|" "$LOG" | tail -1 | grep -oE "[0-9]+")
P=$(pgrep -f "train_ab.py --arch v53dn" | head -1)
echo "=== 60 秒内训练进程 CPU 占用（top 两次采样；100% = 吃满一个核）==="
top -b -n 2 -d 5 -p "$P" 2>/dev/null | tail -1
echo "=== GPU 10 秒采样（sm% = 有 kernel 在跑的时间占比；mclk/pclk = 显存/SM 时钟 MHz）==="
nvidia-smi dmon -s puc -c 10 2>/dev/null | cut -c1-80
sleep 45
s2=$(grep -oE "step +[0-9]+ \|" "$LOG" | tail -1 | grep -oE "[0-9]+")
t2=$(date '+%T')
echo "=== 瞬时步速：step $s1 -> $s2（约 $((60 + 10)) 秒）==="
awk -v a="$s1" -v b="$s2" -v t=70 'BEGIN { if (b > a) printf "  约 %.0f ms/step => %.1f 万 token/s（12288 tok/step）\n", t * 1000 / (b - a), 12288 * (b - a) / t / 1e4; else print "  不足一格，无法估计" }'
echo "=== GPU 当前 ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,power.limit,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu --format=csv,noheader
echo "=== 训练进程 CPU 累计时间 vs 墙钟（自启动起）==="
ps -o pid,etimes,times,pcpu,comm -p "$P" | tail -1 | awk '{printf "  墙钟 %d 秒 | CPU 时间 %d 秒 | 平均占用 %.0f%% of one core\n", $2, $3, ($2>0 ? $3*100.0/$2 : 0) }'
