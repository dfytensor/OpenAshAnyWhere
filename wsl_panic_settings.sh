#!/bin/bash
# wsl_panic_settings.sh — WSL 内核的 panic 设置与版本（只读）；以及三份崩溃报告的首行签名对比
echo "=== kernel / WSL version ==="
uname -r
cat /proc/sys/kernel/panic_on_warn /proc/sys/kernel/panic /proc/sys/kernel/panic_on_oops 2>&1 | tr '\n' ' '; echo "  <- panic_on_warn / panic(timeout) / panic_on_oops"
if [ -r /proc/config.gz ]; then
  zcat /proc/config.gz | grep -E "^CONFIG_PANIC_ON_WARN|^CONFIG_PANIC_ON_OOPS|^CONFIG_FORTIFY_SOURCE|^CONFIG_BUG=" | tr '\n' ' '; echo
else
  echo "(no /proc/config.gz)"
fi
echo "=== sysctl persistence hooks ==="
ls /etc/sysctl.d/ 2>/dev/null | tr '\n' ' '; echo
grep -rn "panic_on_warn" /etc/sysctl.conf /etc/sysctl.d/ 2>/dev/null | head -3
ps -p 1 -o comm= 2>/dev/null
echo "=== /etc/wsl.conf ==="
cat /etc/wsl.conf 2>/dev/null | head -12
