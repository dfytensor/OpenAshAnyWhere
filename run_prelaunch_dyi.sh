#!/bin/bash
# run_prelaunch_dyi.sh — 把 prelaunch_dyi.sh 的完整输出与真实退出码写进 prelaunch_dyi.out。参数原样传给 prelaunch_dyi.sh（--cpu-only = 不重跑冒烟）。
#   为什么要多这一层：含 $? 的命令经 `wsl -e bash -c "..."` 传时，PowerShell 会先把自己的 $? 解释掉——第一次这么写，记录的末行成了 rc=True。
cd /mnt/f/OpenASH2605
bash prelaunch_dyi.sh "$@" > prelaunch_dyi.out 2>&1
rc=$?
echo "=== prelaunch_dyi wrapper: rc=$rc $(date '+%F %T') (args: $*) ===" >> prelaunch_dyi.out
grep -vE '^[0-9]+:' prelaunch_dyi.out | grep -vE '^$' | tail -n 60
exit $rc
