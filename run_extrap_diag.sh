#!/bin/bash
# run_extrap_diag.sh — FRSMASH v3.7 的长度外推诊断（只推理）。GPU 上有训练 / 冒烟进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_gm3.sh|[s]moke_gm2.sh" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u frsm37_threeq_60m/extrap_diag.py > frsm37_threeq_60m/extrap_diag.out 2>&1
rc=$?
echo "extrap diag exit=$rc"
exit $rc
