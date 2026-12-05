#!/bin/bash
# stop_chain.sh — 停掉 pre_probe.sh 链（含它拉起的 lr_probe.sh / run_test_ce_bwd.sh / 训练进程）。先杀链脚本再杀子进程。
cd /mnt/f/OpenASH2605
pkill -f "bash pre_probe.sh" 2>/dev/null
pkill -f "bash lr_probe.sh" 2>/dev/null
pkill -f "bash run_test_ce_bwd.sh" 2>/dev/null
pkill -f "bash run_profile_leaf.sh" 2>/dev/null
pkill -f "test_ce_bwd.py" 2>/dev/null
pkill -f "profile_leaf.py" 2>/dev/null
pkill -f "train_ab.py" 2>/dev/null
sleep 4
pkill -9 -f "train_ab.py" 2>/dev/null
sleep 2
echo "still alive:"
pgrep -fa "pre_probe|lr_probe|test_ce_bwd|profile_leaf|train_ab" | grep -v pgrep | cut -c1-110 || echo "(none)"
echo "--- lr_probe status ---"
cat /mnt/e/OpenASH_loom/lr_probe/status.txt 2>/dev/null | tail -4 || echo "(no status file)"
ls -la --time-style=+%H:%M:%S /mnt/e/OpenASH_loom/lr_probe/ 2>/dev/null | cut -c24- | tail -6
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
