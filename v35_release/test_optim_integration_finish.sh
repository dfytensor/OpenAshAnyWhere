#!/bin/bash
# test_optim_integration_finish.sh — 接入回归被 WSL 拆机打断后的收尾：只补跑第 3 段（AdamW, v53dmp, 300 步）并出汇总
#   第 1、2 段的产物（head/new/dm_a/dm_b）完好，不重跑。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
T=/mnt/e/OpenASH_loom/optim_test
C2="--arch v53dmp --warmup 50 --eval_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt"
rm -rf "$T/ad_a"
echo "3) adamw 300 steps on v53dmp  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 --steps 300 --out "$T/ad_a" > "$T/ad_a.log" 2>&1; echo "   exit=$? $(date '+%T')"
bash run_py.sh optim_test_summary.py
