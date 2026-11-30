#!/bin/bash
# diag_9p.sh — WSL 到 Windows 盘的文件通道（9p）诊断：内核栈、dmesg、F:/E: 读速
cd /mnt/f/OpenASH2605
P=$(pgrep -f "train_ab.py --arch v53dms" | head -1)
echo "now: $(date '+%F %T') | dms pid=$P"
echo "=== kernel stack of main thread ==="; cat /proc/$P/stack 2>/dev/null | head -12
echo "=== dmesg tail (errors / 9p / drvfs) ==="; dmesg 2>/dev/null | grep -i -E "9p|drvfs|error|I/O|reset|hung" | tail -8 | cut -c1-200
echo "=== mounts ==="; mount | grep -E " /mnt/[ef] " | cut -c1-160
echo "=== read speed: F: (python stdlib file, 64MB from data zip) ==="
dd if=/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt of=/dev/null bs=1M count=64 2>&1 | tail -1
echo "=== read speed: E: again (64MB) ==="
dd if=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt of=/dev/null bs=1M count=64 2>&1 | tail -1
echo "=== small-file import speed test: python -c import sys only, from /mnt/f venv ==="
( time wsl_venv/bin/python -c "print('ok')" ) 2>&1 | grep -E "ok|real"
echo "=== dms log bytes now: $(stat -c %s /mnt/e/OpenASH_loom/full_v53dms_160k_wsl.log) | process state: $(ps -o stat= -p $P) cpu=$(ps -o times= -p $P)s"
