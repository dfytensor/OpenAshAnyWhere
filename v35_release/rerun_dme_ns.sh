#!/bin/bash
# rerun_dme_ns.sh — 手动重跑 dme_ns bench → 预注册判读 → （GPU 空闲后）torch.compile 实验重跑
# 此前一次 bench 在 @2048 因评估批 bs=32 顶满显存而爬行，已被终止
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/after_dme_ns_status.txt"
echo "after_dme_ns: bench RERUN start $(date '+%F %T')" >> "$ST"
bash run_dme_ns_bench.sh > probe_dme_ns_bench.run 2>&1
echo "after_dme_ns: bench rc=$? $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_dme_ns.py > verdict_dme_ns.out 2>&1
echo "after_dme_ns: verdict rc=$? $(date '+%F %T')" >> "$ST"
echo "after_dme_ns: DONE $(date '+%F %T')" >> "$ST"
bash run_speed_bench.sh compile reduce-overhead
cp speed_bench.out speed_bench_compile.out
echo "compile exit line (rerun 2): $(tail -1 speed_bench_compile.out)" >> speed_bench.status
echo "run_speed5 done $(date '+%F %T')" >> speed_bench.status
