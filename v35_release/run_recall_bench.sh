#!/bin/bash
# run_recall_bench.sh — RECALL-终局的官方四探针：dms8@160k / GDN@320k / dms@160k（4 epoch）+ 各自 3 epoch 中途点
# 结果当场归档到 v35_release/results/longrange_results_recall_dms8.json
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
wsl_venv/bin/python -u bench_longrange.py > probe_recall_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_recall_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_recall_dms8.json
  echo "archived -> v35_release/results/longrange_results_recall_dms8.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_recall_bench.out)"
grep -F "[load " probe_recall_bench.out
grep -F "结果已存" probe_recall_bench.out
tail -3 probe_recall_bench.out | grep -i -E "error|memory" | head -2
exit $rc
