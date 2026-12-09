#!/bin/bash
# run_extrap_tail.sh — FRSMASH v3.7 外推诊断的收尾两节（只推理）。GPU 上有训练 / 冒烟进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_gm3.sh|[s]moke_gm2.sh|[s]moke_lean.py" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u frsm37_threeq_60m/extrap_tail.py > frsm37_threeq_60m/extrap_tail.out 2>&1
rc=$?
echo "extrap tail exit=$rc"
exit $rc
