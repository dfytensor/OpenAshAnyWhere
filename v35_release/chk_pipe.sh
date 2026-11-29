#!/bin/bash
# chk_pipe.sh — dme_ns@40k 流水线状态：训练退出状态、接力脚本状态、产物文件、bench 日志尾部
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
echo "now: $(date '+%F %T')"
echo "=== dme_ns_status ==="; cat $ROOT/dme_ns_status.txt
echo "=== after_dme_ns_status ==="; cat $ROOT/after_dme_ns_status.txt 2>/dev/null || echo "(not created yet)"
echo "=== speed_bench.status (tail 3) ==="; tail -3 speed_bench.status
echo "=== artifacts ==="; ls -la probe_dme_ns_bench.out probe_dme_ns_bench.run verdict_dme_ns.out speed_bench_compile.out 2>&1 | cut -c1-130
echo "=== training log tail ==="; tail -4 $ROOT/full_v53dme_ns_40k_wsl.log | cut -c1-160
echo "=== bench log tail ==="; tail -4 probe_dme_ns_bench.out 2>/dev/null | cut -c1-200
