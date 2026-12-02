#!/bin/bash
# recall4_diag.sh — RECALL-4 链为什么没活下来：状态文件全文、进程、loginctl 会话
cd /mnt/f/OpenASH2605
echo "=== recall4_status.txt ==="
cat /mnt/e/OpenASH_loom/recall4_status.txt
echo "=== processes ==="
pgrep -fa "chain_recall4|sleep 120|sleep 300" | grep -v pgrep | cut -c1-120
echo "=== loginctl sessions ==="
loginctl list-sessions --no-legend 2>/dev/null | head -12
echo "=== logind KillUserProcesses ==="
grep -E "^#?KillUserProcesses" /etc/systemd/logind.conf 2>/dev/null
echo "=== how recall3's chain was started (its session) ==="
ps -o pid,ppid,pgid,sid,etime,args -p 465,510 2>/dev/null | cut -c1-120
