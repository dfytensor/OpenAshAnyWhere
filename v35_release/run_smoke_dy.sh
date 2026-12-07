#!/bin/bash
# run_smoke_dy.sh — 只跑 smoke_lean.py 的 dy 配置（LEAN-2：dx + 满秩词嵌入；GPU 空闲时约 1 分钟）。环境变量与 chain_lean2.sh 相同。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
env LEAN_ARCH=v53dy LEAN_EXPECTED_PARAMS=105494237 LEAN_EXPECTED_EM=full wsl_venv/bin/python -u smoke_lean.py fused > smoke_lean2.out 2>&1
echo "smoke_dy exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' smoke_lean2.out | tail -14
