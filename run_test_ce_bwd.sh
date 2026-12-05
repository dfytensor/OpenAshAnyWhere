#!/bin/bash
# run_test_ce_bwd.sh — v5.3-CEB 的数值对照与耗时（补丁已打、GPU 空闲时约 2 分钟；脚本自己翻开关，运行时不要设环境变量）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset OPENASH_CE_BF16_BWD OPENASH_CE_BWD_CHUNK
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
grep -c "_CE_BF16_BWD" open_ash_v3.py | sed 's/^/patch markers in open_ash_v3.py: /'
bash run_py.sh test_ce_bwd.py
