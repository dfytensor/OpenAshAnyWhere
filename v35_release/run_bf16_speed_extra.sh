#!/bin/bash
# run_bf16_speed_extra.sh — test_bf16_speed.py 的三项补充 + 冒烟对照（新开关开 / 关各一次）。GPU 空闲时约 4 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "######## 1. extra test ########"
OPENASH_TRITON_FUSE=1 wsl_venv/bin/python -u test_bf16_speed_extra.py > test_bf16_speed_extra.out 2>&1; echo "extra exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_bf16_speed_extra.out
echo "######## 2. smoke: new switches ON ########"
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 bash run_smoke_dmp.sh > /dev/null 2>&1
cp smoke_dmp.out smoke_dmp_newflags.out; grep -a -E '^4\)|^4b\)|^5\)' smoke_dmp_newflags.out
echo "######## 3. smoke: new switches OFF (chain config) ########"
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 bash run_smoke_dmp.sh > /dev/null 2>&1
cp smoke_dmp.out smoke_dmp_chain.out; grep -a -E '^4\)|^4b\)|^5\)' smoke_dmp_chain.out
echo "=== done $(date '+%F %T') ==="
