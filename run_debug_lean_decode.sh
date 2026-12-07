#!/bin/bash
# run_debug_lean_decode.sh — 只跑 debug_lean_decode.py（解码一致性对照：dx 对 dmn，bf16 对 fp32）。环境变量与 chain_lean.sh 相同。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
wsl_venv/bin/python -u debug_lean_decode.py > debug_lean_decode.out 2>&1
echo "debug_lean_decode exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' debug_lean_decode.out | tail -12
