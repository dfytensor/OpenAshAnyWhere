#!/bin/bash
# relaunch_recall4.sh — 归档上一次（被源码门假阳性拦下的）状态文件，验证门，然后用监督脚本重新拉起 RECALL-4 链
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/recall4_status.txt
bash -n chain_recall4.sh || { echo "SYNTAX ERROR in chain_recall4.sh"; exit 1; }
echo "=== gate check (content only) ==="
git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; echo "gate exit=$? (0 = clean; must be 0 before launch)"
echo "=== tracked files that would be committed by the next commit (must include chain_recall4.sh) ==="
git status --short -- chain_recall4.sh
