#!/bin/bash
# run_speed4.sh — 等 run_speed3（ce-chunk）结束后重跑 torch.compile 两种模式（上一次因脚本 lambda 未接收 fused_ce 而失败）
cd /mnt/f/OpenASH2605
while ! grep -q "run_speed3 done" speed_bench.status 2>/dev/null; do sleep 30; done
bash run_speed_bench.sh compile reduce-overhead
cp speed_bench.out speed_bench_compile.out
echo "compile exit line (rerun): $(tail -1 speed_bench_compile.out)" >> speed_bench.status
echo "run_speed4 done $(date '+%F %T')" >> speed_bench.status
