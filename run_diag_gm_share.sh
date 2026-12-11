#!/bin/bash
# run_diag_gm_share.sh — 推理时改 GM-3 / GM-3R 的 MEM 键身份段占比，看召回与 ppl 的响应曲线（只读权重；GPU 空闲时约 6 分钟）。
#   GPU 上有训练 / 链进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[c]hain_" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u diag_gm_share.py > diag_gm_share.run 2>&1
rc=$?
echo "diag gm share exit=$rc"
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata|^\s*$' diag_gm_share.run | tail -22
exit $rc
