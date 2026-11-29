#!/bin/bash
# run_speed2.sh — 第二跑：剖析（约 2 分钟）→ 存档 → torch.compile 两种模式（慢，不确定）→ 存档 → 写状态文件
cd /mnt/f/OpenASH2605
rm -f speed_bench.status
cp speed_bench.out speed_bench_run1.out 2>/dev/null
bash run_speed_bench.sh profile
cp speed_bench.out speed_bench_profile.out
echo "profile exit line: $(tail -1 speed_bench_profile.out)" > speed_bench.status
bash run_speed_bench.sh compile reduce-overhead
cp speed_bench.out speed_bench_compile.out
echo "compile exit line: $(tail -1 speed_bench_compile.out)" >> speed_bench.status
echo "run_speed2 done $(date '+%F %T')" >> speed_bench.status
