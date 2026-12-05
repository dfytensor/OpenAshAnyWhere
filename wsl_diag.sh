#!/bin/bash
# wsl_diag.sh — 只读诊断：虚拟机开机多久、链与训练进程是否在、内核日志里的 OOM / 杀进程记录（用 root 运行才能读 dmesg）
echo "=== now $(date '+%F %T') | VM uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
echo "=== processes (chain / training / supervisor) ==="
ps -eo pid,ppid,etime,rss,args 2>/dev/null | grep -E "chain_recall5|train_ab.py|recall5_supervise|smoke_dmp|run_py.sh" | grep -v grep | cut -c1-190 || echo "(none)"
echo "=== memory ==="
free -g | head -3
echo "=== dmesg: boot time and the last lines mentioning OOM / killed / MCE / panic / segfault ==="
dmesg 2>/dev/null | head -1
dmesg 2>/dev/null | grep -i -E "out of memory|oom-kill|killed process|mce:|panic|segfault|traps:|dxg.*(error|fail|timeout)|hv_|init:.*(exit|kill)|session" | tail -25 || echo "(dmesg not readable)"
echo "=== dmesg tail (last 12) ==="
dmesg 2>/dev/null | tail -12 | cut -c1-200
