#!/bin/bash
# run_deadcode_check.sh — 逐位不变的提速项（衰减扫描前向的死代码、MoE 全选中快路径）的检查，约 7 分钟：
#   1. 现行链配置与第二批配置下 hash_fused_step.py 的输出对改动前逐字节相同（前向、梯度、续块、60 步解码）
#   2. 现行耗时对 GDN（同进程交替；含交叉熵反向整块的试测）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
bash run_hash_fused.sh hash_fused_step_dead_chain.out chain
bash run_hash_fused.sh hash_fused_step_dead_new.out new
grep -E '^1\)|^2\)|^3\)' hash_fused_step_before.out > /tmp/hd_ref_chain.txt
grep -E '^1\)|^2\)|^3\)' hash_fused_step_new.out > /tmp/hd_ref_new.txt
grep -E '^1\)|^2\)|^3\)' hash_fused_step_dead_chain.out > /tmp/hd_now_chain.txt
grep -E '^1\)|^2\)|^3\)' hash_fused_step_dead_new.out > /tmp/hd_now_new.txt
if cmp -s /tmp/hd_ref_chain.txt /tmp/hd_now_chain.txt; then echo "CHAIN-CONFIG BITWISE UNCHANGED"; else echo "CHAIN-CONFIG DIFFERS"; diff /tmp/hd_ref_chain.txt /tmp/hd_now_chain.txt; fi
if cmp -s /tmp/hd_ref_new.txt /tmp/hd_now_new.txt; then echo "SECOND-BATCH-CONFIG BITWISE UNCHANGED"; else echo "SECOND-BATCH-CONFIG DIFFERS"; diff /tmp/hd_ref_new.txt /tmp/hd_now_new.txt; fi
bash run_timing_gdn_gap.sh
