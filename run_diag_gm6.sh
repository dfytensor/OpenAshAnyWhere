#!/bin/bash
# run_diag_gm6.sh [checkpoint-dir-name] — GM-6 的 EST-PTR 机制读数（只读；GPU 空闲时约 4 分钟）。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u diag_gm6.py "${1:-full_gdnm6_160k}" > diag_gm6.run 2>&1
rc=$?
echo "diag gm6 exit=$rc"
exit $rc
