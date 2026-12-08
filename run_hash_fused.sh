#!/bin/bash
# run_hash_fused.sh — 跑 hash_fused_step.py（固定种子、固定批次的数值指纹）。
#   用法：bash run_hash_fused.sh <输出文件名> [chain|new|tf2]
#     chain（默认）：现行链配置（交叉熵 bf16 反向 + Triton 融合 + FLA 输入打包，其余关闭）
#     new          ：再加 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1（第二批加速）
#     tf2          ：再加 OPENASH_TRITON_FUSE2=1（第三批融合）
#     tf3          ：再加 OPENASH_TRITON_FUSE3=1（第四批：衰减扫描反向重写 + MoE 全选中快路径）
#     tf4          ：再加 OPENASH_TRITON_FUSE4=1（第五批：交叉熵直接读 bf16 logits + 前向的 logits 留给反向；逐位不变）
#     tf5          ：再加 OPENASH_TRITON_FUSE5=1（第五批：短卷积块融合）
#   改代码前后用同一种模式各跑一次，输出应逐字节相同 = 该配置下数值逐位不变。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
unset OPENASH_FLA_BF16_IN OPENASH_CE_BF16_GEMM OPENASH_TRITON_FUSE2 OPENASH_TRITON_FUSE3 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK
unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5
if [ "$2" = "new" ] || [ "$2" = "tf2" ] || [ "$2" = "tf3" ] || [ "$2" = "tf4" ] || [ "$2" = "tf5" ]; then export OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1; fi
if [ "$2" = "tf2" ] || [ "$2" = "tf3" ] || [ "$2" = "tf4" ] || [ "$2" = "tf5" ]; then export OPENASH_TRITON_FUSE2=1; fi
if [ "$2" = "tf3" ] || [ "$2" = "tf4" ] || [ "$2" = "tf5" ]; then export OPENASH_TRITON_FUSE3=1; fi
if [ "$2" = "tf4" ] || [ "$2" = "tf5" ]; then export OPENASH_TRITON_FUSE4=1; fi
if [ "$2" = "tf5" ]; then export OPENASH_TRITON_FUSE5=1; fi
wsl_venv/bin/python -u hash_fused_step.py > "$1" 2>&1
echo "exit=$?" >> "$1"
