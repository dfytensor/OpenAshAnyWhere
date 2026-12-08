#!/bin/bash
# run_unit_glue.sh — 只跑 test_fused_glue_ops.py（第五批胶水内核的单元测试；GPU 空闲时不到 1 分钟）。
cd /mnt/f/OpenASH2605
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
wsl_venv/bin/python -u test_fused_glue_ops.py > test_fused_glue_ops.out 2>&1
echo "unit exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_fused_glue_ops.out | tail -16
