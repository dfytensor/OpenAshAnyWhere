#!/bin/bash
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1
unset OPENASH_TRITON_FUSE3
wsl_venv/bin/python -u debug_bypass_anomaly.py > debug_bypass_anomaly.out 2>&1
echo "exit=$?"
