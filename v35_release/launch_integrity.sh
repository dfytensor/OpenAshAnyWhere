#!/bin/bash
# launch_integrity.sh — 同时启动：fastdata 缓存重建（到独立目录）+ E: 盘全量 CRC 扫描
cd /mnt/f/OpenASH2605
nohup bash rebuild_fastdata.sh > /dev/null 2>&1 &
nohup wsl_venv/bin/python -u scan_integrity.py > scan_integrity.out 2>&1 &
sleep 2
pgrep -fa "rebuild_fastdata|scan_integrity|fastdata" | grep -v pgrep | cut -c1-90
