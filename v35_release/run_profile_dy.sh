#!/bin/bash
# run_profile_dy.sh — 精简版 dy 的一步训练热点表（profile_hot_ops.py 以 HOT_ARCH 运行）。用法：run_profile_dy.sh [arch=v53dy] [行数=60]
#   环境里给了 OPENASH_TRITON_FUSE4 / FUSE5 就按给的开关剖析；GPU 空闲时约 3 分钟。输出 profile_dy_<arch>_tf<N>.out
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
ARCH=${1:-v53dy}
TAG=${TAG:-tf4}
if [ "$TAG" = "tf5" ]; then export OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1; fi
if [ "$TAG" = "tf4" ]; then export OPENASH_TRITON_FUSE4=1; unset OPENASH_TRITON_FUSE5; fi
if [ "$TAG" = "tf3" ]; then unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5; fi
OUT=profile_dy_${ARCH}_${TAG}.out
HOT_ARCH=$ARCH HOT_FUSED=1 HOT_ROWS=${2:-60} wsl_venv/bin/python -u profile_hot_ops.py > $OUT 2>&1
echo "profile exit=$? -> $OUT"
grep -E '^torch|^kernel' $OUT
