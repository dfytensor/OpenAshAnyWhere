#!/bin/bash
# run_test_fused_full.sh — fused_norm_ops 的全尺寸（bs32×384）数值对照 + 耗时（GPU 空闲时跑，约 20 秒）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
OUT="${FUSED_TEST_OUT:-test_fused_full.out}"
wsl_venv/bin/python -u test_fused_norm_ops.py --full > "$OUT" 2>&1
echo "exit=$? -> $OUT"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /|_warn_once" "$OUT"
