#!/bin/bash
# run_diag_gm3_mech.sh — GM-3 的机制读数（只读；约 4 分钟）。GPU 上有训练 / 冒烟进程时拒绝运行。
#   OUT_NAME=文件名（默认 diag_gm3_mech.out）；SKIP_EVAL=1 时跳过旁路开关的评测，只重算键的统计量。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_lean.py" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT_NAME="${OUT_NAME:-diag_gm3_mech.out}"
export SKIP_EVAL="${SKIP_EVAL:-0}"
wsl_venv/bin/python -u diag_gm3_mech.py > "$OUT_NAME" 2>&1
rc=$?
echo "diag gm3 mech exit=$rc -> $OUT_NAME"
exit $rc
