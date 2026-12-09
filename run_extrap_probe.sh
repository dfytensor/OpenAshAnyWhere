#!/bin/bash
# run_extrap_probe.sh — FRSMASH v3.7 前向可重复性探针（只推理）。GPU 上有训练 / 冒烟进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_gm3.sh|[s]moke_gm2.sh" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
wsl_venv/bin/python -u frsm37_threeq_60m/extrap_probe.py > frsm37_threeq_60m/extrap_probe.out 2>&1
rc=$?
echo "extrap probe exit=$rc"
exit $rc
