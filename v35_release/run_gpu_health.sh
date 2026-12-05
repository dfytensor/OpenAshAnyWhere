#!/bin/bash
# run_gpu_health.sh — GPU 体检；参数：1 = DMuon 用 NS graph（默认），0 = 逐次发射
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//')"
NSGRAPH=${1:-1} wsl_venv/bin/python -u gpu_health.py > gpu_health.out 2>&1
echo "exit=$?"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /" gpu_health.out | tail -16
