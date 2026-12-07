#!/bin/bash
# run_lean2_bench.sh — LEAN-2 的官方四探针 bench；要评的模型由环境变量 BENCH_KEYS 指定。
#   归档到 v35_release/results/longrange_results_lean_dy.json（bench 不开任何加速开关，与归档数字同口径）。
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
wsl_venv/bin/python -u bench_longrange.py > probe_lean2_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "longrange_results.json" probe_lean2_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_lean_dy.json
  echo "archived -> v35_release/results/longrange_results_lean_dy.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_lean2_bench.out)"
grep -F "[load " probe_lean2_bench.out
exit $rc
