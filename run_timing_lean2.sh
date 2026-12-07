#!/bin/bash
# run_timing_lean2.sh — 真实精简版各候选几何（FFN 已补足）的耗时（每个候选一个进程；GPU 空闲时共约 8 分钟）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
rm -f timing_lean2.out
for cfg in "5 256 4864" "6 256 3584" "7 240 2816" "4 256 6656"; do
  wsl_venv/bin/python -u timing_lean2.py $cfg > timing_lean2_tmp.out 2>&1
  echo "timing_lean2 $cfg exit=$?" | tee -a timing_lean2.out
  grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|_cpu_device_warning' timing_lean2_tmp.out | tee -a timing_lean2.out
done
