#!/bin/bash
# run_lc_trend.sh — 趋势 bench（非预注册，只记录）：两个模型在 2000 / 4000 / 6000 步的中间 checkpoint
#   （约 24.6M / 49.2M / 73.7M token）。中间 checkpoint 复制成独立目录（bench 按 <key>/model.pt 加载、按目录名前缀识别架构），
#   bench 之后删除副本。结果归档到 v35_release/results/longrange_results_lc_trend.json。
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
KEYS=""
for s in 2000 4000 6000; do
  for base in full_v53dmk_160k_lc100m full_gdn_320k_lc100m; do
    if [ -f "/mnt/e/OpenASH_loom/$base/model_step$s.pt" ]; then
      mkdir -p "/mnt/e/OpenASH_loom/${base}_s${s}"
      cp "/mnt/e/OpenASH_loom/$base/model_step$s.pt" "/mnt/e/OpenASH_loom/${base}_s${s}/model.pt"
      KEYS="$KEYS,${base}_s${s}"
    fi
  done
done
export BENCH_KEYS="${KEYS#,}"
echo "trend BENCH_KEYS=$BENCH_KEYS"
[ -n "$BENCH_KEYS" ] || { echo "no intermediate checkpoints found"; exit 0; }
wsl_venv/bin/python -u bench_longrange.py > probe_lc_trend.out 2>&1
rc=$?
echo "trend bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_lc_trend.out; then
  cp longrange_results.json v35_release/results/longrange_results_lc_trend.json
  echo "archived -> v35_release/results/longrange_results_lc_trend.json"
fi
grep -F "[load " probe_lc_trend.out
for s in 2000 4000 6000; do
  for base in full_v53dmk_160k_lc100m full_gdn_320k_lc100m; do rm -rf "/mnt/e/OpenASH_loom/${base}_s${s}"; done
done
exit $rc
