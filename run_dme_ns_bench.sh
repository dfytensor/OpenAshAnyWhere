#!/bin/bash
# run_dme_ns_bench.sh — dme_ns@40k（E: 盘）对四个归档模型的官方四探针（训练期间不得运行）
# 结果归档到 v35_release/results/longrange_results_dme_ns40k.json
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py" > /dev/null; then echo "REFUSING: a train_ab.py process is alive"; exit 3; fi
wsl_venv/bin/python -u bench_longrange.py > probe_dme_ns_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_dme_ns_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_dme_ns40k.json
  echo "archived -> v35_release/results/longrange_results_dme_ns40k.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_dme_ns_bench.out)"
grep -F "[load " probe_dme_ns_bench.out
grep -F "结果已存" probe_dme_ns_bench.out
tail -3 probe_dme_ns_bench.out | grep -i -E "error|memory" | head -2
exit $rc
