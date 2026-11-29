#!/bin/bash
# run_speed3.sh — 等 run_speed2（compile）结束后：ce-chunk（4 种分块的步时 + 前 5 步 loss）→ ce-chunk-long（600 步曲线对照）
cd /mnt/f/OpenASH2605
while ! grep -q "run_speed2 done" speed_bench.status 2>/dev/null; do sleep 30; done
bash run_speed_bench.sh ce-chunk ce-chunk-long
cp speed_bench.out speed_bench_cechunk.out
echo "ce-chunk exit line: $(tail -1 speed_bench_cechunk.out)" >> speed_bench.status
echo "run_speed3 done $(date '+%F %T')" >> speed_bench.status
