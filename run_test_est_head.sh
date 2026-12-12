#!/bin/bash
# run_test_est_head.sh — EST 头接入模型之后的功能检查（迭代用；须在 add_est.py 打上补丁之后）。环境变量 = dy 的链的训练阶段。
#   GPU 上有训练 / 链进程时拒绝运行。输出 test_est_head.out。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
wsl_venv/bin/python -u test_est_head.py > test_est_head.out 2>&1
rc=$?
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata|^\s*$' test_est_head.out | tail -n ${1:-16}
echo "EST HEAD exit=$rc"
exit $rc
