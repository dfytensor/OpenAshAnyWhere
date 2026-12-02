#!/bin/bash
# recall3_supervise.sh — 由 Windows 侧每 5 分钟调用：RECALL-3 链不在运行且未完成 → 重新拉起（自动续训）
#   背景：2026-12-01 WSL 虚拟机在宿主侧被拆，链/训练/看门狗一起消失。本脚本所在的 wsl 调用会把停掉的 WSL 拉起来。
#   教训（2026-12-03，见 recall4_supervise.sh）：拉起后必须等几秒再退出，否则后台进程在 exec 到 nohup 之前就被会话收尾清掉。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/recall3_status.txt
if pgrep -f "bash chain_recall3.sh" > /dev/null; then exit 0; fi
if grep -q -E "recall3 chain DONE|recall3 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "recall3 supervisor: chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_recall3.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_recall3.sh" > /dev/null; then
  echo "recall3 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "recall3 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
