#!/bin/bash
# recall4_foreground_test.sh — 在同一会话里手工执行监督脚本，看链是否启动、写了什么、会话内是否存活
cd /mnt/f/OpenASH2605
echo "--- before ---"; pgrep -fa "chain_recall4" | grep -v pgrep || echo "(no chain process)"
bash recall4_supervise.sh
sleep 4
echo "--- 4 s after supervisor run (same session) ---"
pgrep -fa "chain_recall4|sleep 300" | grep -v pgrep || echo "(no chain process)"
echo "--- status tail ---"
tail -4 /mnt/e/OpenASH_loom/recall4_status.txt
echo "--- bash -x of the chain's first lines (dry, no side effects beyond a status line) ---"
bash -x chain_recall4.sh 2>&1 | head -12 &
sleep 2; kill %1 2>/dev/null; wait 2>/dev/null
