#!/bin/bash
# run_timing_gdn_gap.sh ???????dmk ??GDN ??????????????????????PU ?????? 3 ?????cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; pgrep -af "[w]sl_venv/bin/python" | cut -c1-100; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
wsl_venv/bin/python -u timing_gdn_gap.py > timing_gdn_gap.out 2>&1
echo "exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' timing_gdn_gap.out
