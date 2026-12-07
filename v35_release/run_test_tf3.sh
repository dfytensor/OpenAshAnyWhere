#!/bin/bash
# run_test_tf3.sh — 只跑 test_tf3_speed.py（TF3：衰减扫描反向重写的完整模型验证）。GPU 空闲时约 5 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1
unset OPENASH_TRITON_FUSE3
wsl_venv/bin/python -u test_tf3_speed.py > test_tf3_speed.out 2>&1
echo "test_tf3_speed exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_tf3_speed.out
