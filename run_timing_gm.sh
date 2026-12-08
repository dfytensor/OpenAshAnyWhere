#!/bin/bash
# run_timing_gm.sh — 只跑 timing_gm.py（GDN / gm / dy 的同进程交替计时；GPU 空闲时约 4 分钟）。输出 timing_gm.out。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
wsl_venv/bin/python -u timing_gm.py > timing_gm.out 2>&1
echo "timing_gm exit=$?"
grep -E '^   (GDN|gm|dy) |gm：|参数' timing_gm.out
