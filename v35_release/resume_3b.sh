#!/bin/bash
# resume_3b.sh — 交叉熵补丁的梯度对照与耗时（重跑）→ 叶子 kernel 剖析（单次尝试；失败不重试）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== resume_3b start $(date '+%F %T') ==="
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "######## 1. 数值对照与耗时 ########"
bash run_test_ce_bwd.sh
echo "######## 2. 叶子 kernel 剖析（单次） ########"
rm -f profile_leaf.out
timeout 900 bash run_profile_leaf.sh 26
echo "=== resume_3b done $(date '+%F %T') ==="
