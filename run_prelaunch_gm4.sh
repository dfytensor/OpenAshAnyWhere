#!/bin/bash
# run_prelaunch_gm4.sh — 把 prelaunch_gm4.sh 的完整输出与真实退出码写进 prelaunch_gm4.out。参数原样传给 prelaunch_gm4.sh（--cpu-only = 不重跑冒烟与 A/B）。
#   含 $? 的命令不要经 `wsl -e bash -c "..."` 传：PowerShell 会先把自己的 $? 解释掉。
cd /mnt/f/OpenASH2605
bash prelaunch_gm4.sh "$@" > prelaunch_gm4.out 2>&1
rc=$?
echo "=== prelaunch_gm4 wrapper: rc=$rc $(date '+%F %T') (args: $*) ===" >> prelaunch_gm4.out
grep -vE '^$' prelaunch_gm4.out | tail -n 75
exit $rc
