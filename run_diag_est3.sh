#!/bin/bash
# run_diag_est3.sh [checkpoint-dir-name] — dye3 的 EST-PTR 机制读数（只读；GPU 空闲时约 4 分钟）。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u diag_est3.py "${1:-full_v53dye3_80k}" > diag_est3.run 2>&1
rc=$?
echo "diag est3 exit=$rc"
exit $rc
