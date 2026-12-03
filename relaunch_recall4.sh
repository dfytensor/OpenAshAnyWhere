#!/bin/bash
# relaunch_recall4.sh — 归档被源码门假阳性拦下的状态文件，然后用监督脚本重新拉起 RECALL-4 链（带 4 秒存活确认）
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/recall4_status.txt
git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null || { echo "gate not clean - not launching"; exit 1; }
[ -f "$ST" ] && mv "$ST" /mnt/e/OpenASH_loom/recall4_status_attempt1_sourcedrift.txt && echo "archived previous status file"
bash recall4_supervise.sh
sleep 2
tail -3 /mnt/e/OpenASH_loom/recall4_status.txt
pgrep -fa "bash chain_recall4.sh" | grep -v pgrep | cut -c1-60
