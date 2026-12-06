#!/bin/bash
# run_timing_phase.sh — CPU 发射时间与墙钟（timing_phase.py），四个加速开关全开。GPU 空闲时约 2 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sft.py|[t]rain_grpo|[t]iming_phase.py" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
wsl_venv/bin/python -u timing_phase.py > timing_phase.out 2>&1
echo "timing_phase exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' timing_phase.out
