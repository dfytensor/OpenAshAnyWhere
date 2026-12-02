#!/bin/bash
# kill_recall4_chain.sh — 停掉等待中的 RECALL-4 链（以便编辑脚本），之后由监督进程重新拉起
for pid in $(pgrep -f "bash chain_recall4.sh"); do echo "killing recall4 chain pid $pid"; kill "$pid"; done
sleep 2
pgrep -fa "bash chain_recall4" | grep -v pgrep || echo "(recall4 chain stopped)"
