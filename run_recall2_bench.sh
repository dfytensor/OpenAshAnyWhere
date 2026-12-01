#!/bin/bash
# run_recall2_bench.sh — RECALL-2 筛选的官方四探针；要测的模型由环境变量 BENCH_KEYS 指定（链按实际跑完的变体给出）
# 结果当场归档到 v35_release/results/longrange_results_recall2_screen.json
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
wsl_venv/bin/python -u bench_longrange.py > probe_recall2_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_recall2_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_recall2_screen.json
  echo "archived -> v35_release/results/longrange_results_recall2_screen.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_recall2_bench.out)"
grep -F "[load " probe_recall2_bench.out
grep -F "结果已存" probe_recall2_bench.out
tail -3 probe_recall2_bench.out | grep -i -E "error|memory" | head -2
exit $rc
