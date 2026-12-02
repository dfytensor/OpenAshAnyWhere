#!/bin/bash
# bg_survive_test.sh — 实验：wsl -e 会话里用 nohup … & 拉起的后台进程，在会话结束后是否存活
#   A：脚本末尾立即退出（监督脚本的写法）   B：nohup setsid … &（新会话）   C：systemd-run --scope（独立 cgroup）
cd /mnt/f/OpenASH2605
case "$1" in
  A) nohup sleep 900 > /dev/null 2>&1 & echo "A launched pid $!" ;;
  B) nohup setsid sleep 901 > /dev/null 2>&1 & echo "B launched pid $!" ;;
  C) systemd-run --scope --quiet --unit=bgtest_$$ sleep 902 2>&1 | head -2; echo "C launched (unit bgtest_$$)" ;;
  check)
    echo "--- alive background sleepers (900/901/902) ---"
    pgrep -fa "sleep 90[012]" | grep -v pgrep || echo "(none)"
    ;;
esac
