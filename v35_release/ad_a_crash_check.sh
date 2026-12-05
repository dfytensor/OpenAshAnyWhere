#!/bin/bash
# ad_a_crash_check.sh — 第 3 段（AdamW, v53dmp, 300 步）为什么中断：日志尾部、WSL 是否重启过、内核/显存事件
cd /mnt/f/OpenASH2605
T=/mnt/e/OpenASH_loom/optim_test
echo "=== now $(date '+%F %T') | WSL init uptime: $(ps -o etime= -p 1 2>/dev/null | tr -d ' ') ==="
echo "=== uptime / boot ==="
uptime
echo "=== ad_a.log tail ==="
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /" "$T/ad_a.log" | tail -14 | cut -c1-200
echo "=== dmesg (last lines: OOM / GPU / hv errors) ==="
dmesg 2>/dev/null | grep -i -E "out of memory|oom|killed process|gpu|dxg|nvrm|hyper-v|hv_|error" | tail -8 | cut -c1-160
echo "=== gpu now ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
