#!/bin/bash
# run_test_fused_small.sh — fused_norm_ops 的小形状数值对照（显存 < 1 GB；不设"GPU 忙则拒绝"的门，可与训练并存）
#   注意：这个脚本有意不检查是否有训练进程在跑——只用于小张量的正确性调试。全尺寸计时请用 run_test_fused_full.sh。
cd /mnt/f/OpenASH2605
OUT="${FUSED_TEST_OUT:-test_fused_small.out}"
wsl_venv/bin/python -u test_fused_norm_ops.py ${FUSED_TEST_ARGS:-} > "$OUT" 2>&1
echo "exit=$? -> $OUT"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /|_warn_once" "$OUT"
