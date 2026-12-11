#!/bin/bash
# run_ab_dyvar.sh — dy 系新变体的发射前 A/B（v53dy 对 $1 指定的 arch，100 步，全精度 loss 与梯度）：环境变量与 dy 的链（chain_dyi.sh）的训练阶段逐字相同。
#   输出 ab_<arch>.out。GPU 上有训练 / 链进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
DYV_ARCH="$1" wsl_venv/bin/python -u ab_dyvar.py > "ab_$1.out" 2>&1
rc=$?
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|^\s*$' "ab_$1.out" | tail -n 24
echo "DYVAR A/B ($1) exit=$rc"
exit $rc
