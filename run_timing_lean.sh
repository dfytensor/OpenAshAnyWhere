#!/bin/bash
# run_timing_lean.sh — 精简版候选几何的参数量与耗时表（每个候选一个进程；GPU 空闲时共约 10 分钟）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
for cfg in "7 240" "6 256" "5 256" "5 240"; do
  wsl_venv/bin/python -u timing_lean.py $cfg > timing_lean_tmp.out 2>&1
  echo "timing_lean $cfg exit=$?"
  grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' timing_lean_tmp.out
done
