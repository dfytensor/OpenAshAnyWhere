#!/bin/bash
# run_test_gdn_mem_fast_cpu.sh — gdn_mem_fast.py 的逻辑检查（CPU，Triton 解释模式；不占 GPU，训练在跑时也可以用）。
cd /mnt/f/OpenASH2605
TRITON_INTERPRET=1 wsl_venv/bin/python -u test_gdn_mem_fast_cpu.py > test_gdn_mem_fast_cpu.out 2>&1
rc=$?
echo "test gdn mem fast cpu exit=$rc"
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|^\s*$' test_gdn_mem_fast_cpu.out | tail -12
exit $rc
