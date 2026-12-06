#!/bin/bash
# run_lc_ctrl3_bench.sh — LC-C3 对照的官方四探针：两个 bs64 续训模型 + 两个 bs32 续训模型 + GDN bs16 续训 + 两个父模型（同场）。
#   结果归档到 v35_release/results/longrange_results_lc_ctrl3.json。
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
export BENCH_KEYS="full_gdn_320k_tc384bs64,full_v53dmk_160k_tc384bs64,full_gdn_320k_tc384,full_v53dmk_160k_tc384,full_gdn_320k_tc384bs16,full_gdn_320k,full_v53dmk_160k"
wsl_venv/bin/python -u bench_longrange.py > probe_lc_ctrl3_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_lc_ctrl3_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_lc_ctrl3.json
  echo "archived -> v35_release/results/longrange_results_lc_ctrl3.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_lc_ctrl3_bench.out)"
grep -F "[load " probe_lc_ctrl3_bench.out
grep -F "结果已存" probe_lc_ctrl3_bench.out
exit $rc
