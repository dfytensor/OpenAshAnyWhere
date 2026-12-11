#!/bin/bash
# run_diag_dy_oracle.sh — 理想读出对照（只读；GPU 空闲时约 3 分钟）。GPU 上有训练 / 链进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u diag_dy_oracle.py > diag_dy_oracle.run 2>&1
rc=$?
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata|^$' diag_dy_oracle.run | tail -n ${1:-100}
echo "diag dy oracle exit=$rc"
exit $rc
