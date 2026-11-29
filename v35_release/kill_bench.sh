#!/bin/bash
# kill_bench.sh + rerun — 终止爬行中的 dme_ns bench 及其接力链，然后用修正版（@2048 评估批随窗长缩放）重跑 bench → 判读
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/after_dme_ns_status.txt"
pkill -f "after_dme_ns.sh"; pkill -f "run_dme_ns_bench.sh"; pkill -f "bench_longrange.py"
sleep 4
echo "after_dme_ns: bench KILLED $(date '+%F %T') (L=2048 with eval bs=32 hit the VRAM ceiling with 5 models loaded: 16 min without progress, GPU 100W) -> rerun with length-scaled eval batch" >> "$ST"
mv probe_dme_ns_bench.out probe_dme_ns_bench_stalled_partial.out
echo "remaining: $(pgrep -fa 'after_dme_ns|run_dme_ns_bench|bench_longrange' | grep -v pgrep | wc -l) procs | GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
nohup bash rerun_dme_ns.sh > /dev/null 2>&1 &
sleep 2
echo "rerun launched: $(pgrep -fa rerun_dme_ns | grep -v pgrep | wc -l) proc"
