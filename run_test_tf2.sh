#!/bin/bash
# run_test_tf2.sh — 只跑 test_tf2_speed.py（第三批压耗时的完整模型验证：数值 + 交替计时 + 300 步配对训练）。GPU 空闲时约 5 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running:"; pgrep -af "[w]sl_venv/bin/python" | cut -c1-120; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1
wsl_venv/bin/python -u test_tf2_speed.py > test_tf2_speed.out 2>&1
echo "test_tf2_speed exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_tf2_speed.out
