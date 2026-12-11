#!/bin/bash
# run_ab_gm4.sh — 发射前的 A/B（gdnm3 对 gdnm4，100 步，全精度 loss 与梯度）：环境变量与 chain_gm3.sh / chain_gm4.sh 的训练阶段逐字相同。
#   GPU 上有训练 / 链进程时拒绝运行。输出 ab_gm4.out。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
wsl_venv/bin/python -u ab_gm4.py > ab_gm4.out 2>&1
rc=$?
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|^\s*$' ab_gm4.out | tail -n 30
echo "GM4 A/B exit=$rc"
exit $rc
