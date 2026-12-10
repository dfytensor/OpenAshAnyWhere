#!/bin/bash
# run_test_gdn_mem_fast.sh — gdn_mem_fast.py 在 GPU 上的验收（只读；约 5 分钟）。GPU 上有训练 / 冒烟进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_gm|[s]moke_sm|[s]moke_lean" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wsl_venv/bin/python -u test_gdn_mem_fast.py > test_gdn_mem_fast.run 2>&1
rc=$?
echo "test gdn mem fast exit=$rc"
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|^\s*$|fastdata' test_gdn_mem_fast.run | tail -24
exit $rc
