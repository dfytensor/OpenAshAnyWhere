#!/bin/bash
# run_timing_dy.sh — 只跑 timing_dy.py（dy / dx / dmn / GDN 的同进程交替计时）。用法：run_timing_dy.sh [tf3|tf4|tf5]
#   tf3 = 六个加速开关（dy 在 LEAN-2 里训练时的配置）；tf4 / tf5 = 再加相应开关。输出 timing_dy_<标签>.out。GPU 空闲时约 3 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
TAG=${1:-tf3}
unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5
if [ "$TAG" = "tf4" ] || [ "$TAG" = "tf5" ]; then export OPENASH_TRITON_FUSE4=1; fi
if [ "$TAG" = "tf5" ]; then export OPENASH_TRITON_FUSE5=1; fi
OUT=timing_dy_$TAG.out
wsl_venv/bin/python -u timing_dy.py > $OUT 2>&1
echo "timing_dy exit=$? -> $OUT"
grep -E '^   (dmn|dx|dy|GDN)|dy：|峰值' $OUT
