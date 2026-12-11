#!/bin/bash
# run_diag_dy_recall.sh — dy 系召回的瓶颈定位（只读；GPU 空闲时约 7 分钟）。GPU 上有训练 / 链进程时拒绝运行。
#   纯张量部分的自测在 CPU 上做过：test_diag_dy_recall_cpu.py（递推对 FLA 自带的纯 torch 参考，最大绝对差 1e-8）。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u diag_dy_recall.py > diag_dy_recall.run 2>&1
rc=$?
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata|^$' diag_dy_recall.run | tail -n ${1:-150}
echo "diag dy recall exit=$rc"
exit $rc
