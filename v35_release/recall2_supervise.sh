#!/bin/bash
# recall2_supervise.sh — 由 Windows 侧每 5 分钟调用：RECALL-2 链不在运行且未完成 → 重新拉起（自动续训）
#   背景：2026-12-01 WSL 虚拟机在宿主侧被拆，链/训练/看门狗一起消失。本脚本所在 的 wsl 调用会把停掉的 WSL 拉起来。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/recall2_status.txt
if pgrep -f "bash chain_recall2.sh" > /dev/null; then exit 0; fi
if grep -q -E "recall2 chain DONE|recall2 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "recall2 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_recall2.sh > /dev/null 2>&1 &
