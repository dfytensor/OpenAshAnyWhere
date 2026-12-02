#!/bin/bash
# recall4_supervise.sh — 由 Windows 侧每 5 分钟调用：
#   放行标记存在、RECALL-4 链不在运行且未完成 → 重新拉起（链内部自己等待 RECALL-3 结束；自动续训）
#   标记不存在 → 什么都不做（预注册尚未提交）
#   教训（2026-12-03）：拉起后会话若立刻结束，后台进程在 exec 到 nohup 之前就被会话收尾清掉（连续三次拉起均未存活）。
#   拉起后必须等几秒再退出，并记录链是否存活。
cd /mnt/f/OpenASH2605
ST=/mnt/e/OpenASH_loom/recall4_status.txt
[ -f /mnt/e/OpenASH_loom/RECALL4_GO ] || exit 0
if pgrep -f "bash chain_recall4.sh" > /dev/null; then exit 0; fi
if grep -q -E "recall4 chain DONE|recall4 chain FAILED" "$ST" 2>/dev/null; then exit 0; fi
echo "recall4 supervisor: go marker present, chain not running and not finished -> relaunch $(date '+%F %T')" >> "$ST"
nohup bash chain_recall4.sh > /dev/null 2>&1 &
sleep 4
if pgrep -f "bash chain_recall4.sh" > /dev/null; then
  echo "recall4 supervisor: chain alive after relaunch $(date '+%F %T')" >> "$ST"
else
  echo "recall4 supervisor: !! chain did NOT survive the relaunch $(date '+%F %T')" >> "$ST"
fi
