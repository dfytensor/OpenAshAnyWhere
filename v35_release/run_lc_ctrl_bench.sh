#!/bin/bash
# run_lc_ctrl_bench.sh — LC-C 对照的官方四探针：窗长 384 续训的两个模型 + LC-1 的两个模型 + 两个父模型（同场配对）。
#   结果归档到 v35_release/results/longrange_results_lc_ctrl.json。
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
export BENCH_KEYS="full_v53dmk_160k_tc384,full_gdn_320k_tc384,full_v53dmk_160k_lc100m,full_gdn_320k_lc100m,full_v53dmk_160k,full_gdn_320k"
wsl_venv/bin/python -u bench_longrange.py > probe_lc_ctrl_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_lc_ctrl_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_lc_ctrl.json
  echo "archived -> v35_release/results/longrange_results_lc_ctrl.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_lc_ctrl_bench.out)"
grep -F "[load " probe_lc_ctrl_bench.out
grep -F "结果已存" probe_lc_ctrl_bench.out
exit $rc
