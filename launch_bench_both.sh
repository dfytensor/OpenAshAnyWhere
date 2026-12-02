#!/bin/bash
# launch_bench_both.sh — 同一发射开销基准：WSL 与 Windows 原生各跑两次（交替），比较 WSL 通道的额外开销
cd /mnt/f/OpenASH2605
for i in 1 2; do
  wsl_venv/bin/python gpu_launch_bench.py WSL 2>&1 | grep -v -E "warning|include|define|note:|\^~"
  /mnt/f/OpenASH2605/.venv/Scripts/python.exe gpu_launch_bench.py Windows 2>&1 | grep -v -E "warning|include|define|note:|\^~"
done
