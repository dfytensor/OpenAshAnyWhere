#!/bin/bash
# optim_test_status.sh — 接入回归（test_optim_integration.sh）的当前进度：走到第几段、各段日志末尾
cd /mnt/f/OpenASH2605
T=/mnt/e/OpenASH_loom/optim_test
echo "=== now $(date '+%F %T') ==="
echo "=== processes ==="
pgrep -fa "train_ab|test_optim_integration" | grep -v pgrep | cut -c1-110 || echo "(none)"
echo "=== run dirs ==="
ls -la --time-style=+%H:%M:%S "$T" 2>/dev/null | awk '{print $6, $7}' | tail -n +2
for f in head.log new.log dm_a.log dm_b1.log dm_b2.log ad_a.log; do
  [ -f "$T/$f" ] || continue
  echo "--- $f (mtime $(date -r "$T/$f" +%H:%M:%S)) ---"
  grep -E "params|^\[dmuon\]|step +[0-9]+ \||>> val|resumed from|resume state saved|stop_after|done ->|Traceback|Error" "$T/$f" | tail -4 | cut -c1-150
done
