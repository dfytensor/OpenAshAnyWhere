#!/bin/bash
# run_diag_gdn_mem_fast3.sh — 定位 eager / 融合键在一步训练里的梯度差（只读，约 2 分钟）。GPU 上有训练 / 冒烟进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_gm|[s]moke_sm|[s]moke_lean" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u diag_gdn_mem_fast3.py > diag_gdn_mem_fast3.run 2>&1
rc=$?
echo "diag gdn mem fast3 exit=$rc"
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|^\s*$|fastdata' diag_gdn_mem_fast3.run | tail -30
exit $rc
