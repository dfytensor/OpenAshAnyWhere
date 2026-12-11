#!/bin/bash
# run_diag_gm_cos.sh — 两种口径下重测 GM-3 / GM-3R / dy / dyR 的同 token 键余弦（只读权重；GPU 空闲时约 2 分钟）。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u diag_gm_cos.py > diag_gm_cos.run 2>&1
rc=$?
echo "diag gm cos exit=$rc"
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata|^\s*$' diag_gm_cos.run | tail -n 24
exit $rc
