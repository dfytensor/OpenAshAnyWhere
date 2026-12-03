#!/bin/bash
# run_restore_gdn160k.sh — 取证 + 恢复 GDN@160k 权重（纯磁盘，不用 GPU），输出落盘
cd /mnt/f/OpenASH2605
wsl_venv/bin/python -u restore_gdn160k.py > restore_gdn160k.out 2>&1
echo "exit=$?"
grep -v -E "warning|include|define|note:|\^~" restore_gdn160k.out | tail -30
