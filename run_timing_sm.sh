#!/bin/bash
# run_timing_sm.sh — 只跑 timing_sm.py（dy / 对照臂 / 侧记忆升级臂 / GDN 的同进程交替计时，TF3 配置）。约 3 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK
wsl_venv/bin/python -u timing_sm.py > timing_sm.out 2>&1
echo "timing_sm exit=$?"
grep -E '^   (dy|zc|dz|GDN) |dz：' timing_sm.out
