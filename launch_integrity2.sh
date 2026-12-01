#!/bin/bash
# launch_integrity2.sh — 第二次损坏后的全面复扫：E: 盘全量 CRC + 当前缓存文件对首次损坏件的逐字节比对
cd /mnt/f/OpenASH2605
nohup wsl_venv/bin/python -u scan_integrity.py > scan_integrity2.out 2>&1 &
nohup bash cmp_flat2.sh > cmp_flat2.out 2>&1 &
sleep 2
pgrep -fa "scan_integrity|cmp_flat2|cmp -l" | grep -v pgrep | cut -c1-90
