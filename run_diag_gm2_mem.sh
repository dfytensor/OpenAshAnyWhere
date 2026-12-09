#!/bin/bash
# run_diag_gm2_mem.sh — diag_gm_mem.py 的 A 部分，跑在 gm2（gdnm2，GM-2）上：MEM 读出比值、旁路关掉后的 @384 与召回。
#   不开加速开关。约 3 分钟。（守护检查必须放在脚本文件里：内联命令行的文字里本身就含 python 的路径，pgrep 会匹配到自己。）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
unset OPENASH_CE_BF16_BWD OPENASH_TRITON_FUSE OPENASH_FLA_BF16_IN OPENASH_CE_BF16_GEMM OPENASH_TRITON_FUSE2 OPENASH_TRITON_FUSE3
unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK
GM_VARIANT=gdnm2 GM_SKIP_B=1 wsl_venv/bin/python -u diag_gm_mem.py > diag_gm2_mem.out 2>&1
echo "diag_gm2_mem exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' diag_gm2_mem.out | tail -11
