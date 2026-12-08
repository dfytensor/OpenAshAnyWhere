#!/bin/bash
# run_test_tf4.sh — 只跑 test_tf4_speed.py（第五批：读出免转换 + TF4 的完整模型验证与同进程计时；GPU 空闲时约 4 分钟）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
unset OPENASH_TRITON_FUSE4
wsl_venv/bin/python -u test_tf4_speed.py > test_tf4_speed.out 2>&1
echo "test_tf4_speed exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_tf4_speed.out | tail -12
