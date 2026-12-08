#!/bin/bash
# run_hash_dy.sh — 精简版 dy 的数值指纹（hash_fused_step.py 以 HASH_ARCH=v53dy 运行）。用法：run_hash_dy.sh <标签> [tf4|tf5]
#   六个加速开关 + 交叉熵分块，与训练链相同；第二个参数 tf4 / tf5 表示再加相应的开关。输出 hash_dy_step_<标签>.out。
#   改代码前后各跑一次，逐字节比较三行指纹。注意：wsl -e bash -lc 后面要把整个调用写成的一个字符串，参数才会传进去。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5
if [ "$2" = "tf4" ] || [ "$2" = "tf5" ]; then export OPENASH_TRITON_FUSE4=1; fi
if [ "$2" = "tf5" ]; then export OPENASH_TRITON_FUSE5=1; fi
HASH_ARCH=${HASH_ARCH:-v53dy} wsl_venv/bin/python -u hash_fused_step.py > "hash_dy_step_$1.out" 2>&1
echo "hash_dy_step_$1 exit=$?"
grep -E '^arch|^1\)|^2\)|^3\)|peak VRAM|Traceback|Error' "hash_dy_step_$1.out"
