#!/bin/bash
# recall_supervise.sh — 由 Windows 侧每 5 分钟调用一次（wsl -e bash -lc '... bash recall_supervise.sh'）
#   背景：2026-12-01 04:28 WSL 虚拟机在宿主侧被拆掉，链/训练/看门狗（全在 WSL 内）一起消失，空转 2.6 小时。
#   逻辑：若链进程不在运行且状态文件里没有 DONE/FAILED → 重新拉起链（链会自动从 resume_latest.pt 续训）。
#   调用本脚本的这个 wsl 命令本身会把停掉的 WSL 拉起来，这正是需要的行为。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/recall_status.txt
if pgrep -f "bash chain_recall.sh" > /dev/null; then exit 0; fi
if grep -q -E "recall chain DONE|recall chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "recall supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_recall.sh > /dev/null 2>&1 &
