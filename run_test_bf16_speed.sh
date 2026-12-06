#!/bin/bash
# run_test_bf16_speed.sh — 只跑 test_bf16_speed.py（两个新加速项在完整模型上的数值偏差、交替计时、续块前向、300 步配对训练）。
#   GPU 空闲时约 7 分钟。输出写 test_bf16_speed.out。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
OPENASH_TRITON_FUSE=1 wsl_venv/bin/python -u test_bf16_speed.py > test_bf16_speed.out 2>&1
echo "test_bf16_speed exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_bf16_speed.out
