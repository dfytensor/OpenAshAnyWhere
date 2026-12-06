#!/bin/bash
# run_lc_ctrl2_bench.sh — LC-C2 对照的官方四探针：GDN@320k 的四个模型同场（原版、续训@384 bs32、续训@384 bs16、续训@2048）。
#   结果归档到 v35_release/results/longrange_results_lc_ctrl2.json。
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
export BENCH_KEYS="full_gdn_320k_tc384bs16,full_gdn_320k_tc384,full_gdn_320k_lc100m,full_gdn_320k"
wsl_venv/bin/python -u bench_longrange.py > probe_lc_ctrl2_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_lc_ctrl2_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_lc_ctrl2.json
  echo "archived -> v35_release/results/longrange_results_lc_ctrl2.json"
fi
grep -F "结果已存" probe_lc_ctrl2_bench.out
exit $rc
