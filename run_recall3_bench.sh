#!/bin/bash
# run_recall3_bench.sh — RECALL-3 终局的官方四探针：dmk@160k / GDN@320k / dms@160k（4 epoch）+ 各自 3 epoch 中途点
# 结果当场归档到 v35_release/results/longrange_results_recall3_dmk.json
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
export BENCH_KEYS="full_v53dmk_160k,full_gdn_320k,full_v53dms_160k,full_v53dmk_120k,full_gdn_240k,full_v53dms_120k"
wsl_venv/bin/python -u bench_longrange.py > probe_recall3_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_recall3_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_recall3_dmk.json
  echo "archived -> v35_release/results/longrange_results_recall3_dmk.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_recall3_bench.out)"
grep -F "[load " probe_recall3_bench.out
grep -F "结果已存" probe_recall3_bench.out
tail -3 probe_recall3_bench.out | grep -i -E "error|memory" | head -2
exit $rc
