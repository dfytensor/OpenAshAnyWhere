#!/bin/bash
# run_diag_gm_mem2.sh — 只跑 diag_gm_mem2.py（GM-1 判读后的核对：gm 的 MEM 头有没有被用起来；dmk@160k 的对照）。不开加速开关。约 4 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
unset OPENASH_CE_BF16_BWD OPENASH_TRITON_FUSE OPENASH_FLA_BF16_IN OPENASH_CE_BF16_GEMM OPENASH_TRITON_FUSE2 OPENASH_TRITON_FUSE3
unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK
wsl_venv/bin/python -u diag_gm_mem2.py > diag_gm_mem2.out 2>&1
echo "diag_gm_mem2 exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' diag_gm_mem2.out | tail -32
