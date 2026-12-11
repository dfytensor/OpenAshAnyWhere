#!/bin/bash
# run_test_idshare_only.sh — 只跑新开关的功能检查（迭代用；完整的回归见 run_idshare_tests.sh）。GPU 上有训练 / 链进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 \
OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096 wsl_venv/bin/python -u test_idshare.py > test_idshare.out 2>&1
rc=$?
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata|^\s*$' test_idshare.out | tail -n ${1:-14}
exit $rc
