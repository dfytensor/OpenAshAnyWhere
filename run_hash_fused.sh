#!/bin/bash
# run_hash_fused.sh — 跑 hash_fused_step.py（固定种子、固定批次的数值指纹）。
#   用法：bash run_hash_fused.sh <输出文件名> [new]
#   不带 new：以「现行链的配置」（交叉熵 bf16 反向 + Triton 融合 + FLA 输入打包，两个新加速项关闭）跑——
#             改代码前后各跑一次，两个文件应逐字节相同。
#   带 new  ：另加两个新加速项（OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1），只看能否跑通与数值是否有限。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
if [ "$2" = "new" ]; then export OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1; else unset OPENASH_FLA_BF16_IN OPENASH_CE_BF16_GEMM; fi
wsl_venv/bin/python -u hash_fused_step.py > "$1" 2>&1
echo "exit=$?" >> "$1"
