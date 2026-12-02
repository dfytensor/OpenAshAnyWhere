#!/bin/bash
# ps_check.sh — 查看 WSL 内的 python / 链进程（避免 PowerShell 引号拆坏）
echo "=== python / chain processes ==="
ps -eo pid,etime,args | grep -E "python|chain_" | grep -v -E "grep|ps_check" | cut -c1-170
echo "=== smoke / init outputs ==="
cd /mnt/f/OpenASH2605
ls -la smoke_shift.out init_regression_dsb.out 2>&1
tail -12 smoke_shift.out 2>/dev/null | grep -v -E "remark:|warning|include|define|note:|\^~"
tail -3 init_regression_dsb.out 2>/dev/null
echo "=== training ==="
grep -E "step +[0-9]+ \|" /mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log | tail -1
