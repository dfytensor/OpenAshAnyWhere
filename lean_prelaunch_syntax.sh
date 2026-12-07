#!/bin/bash
# lean_prelaunch_syntax.sh — LEAN-1 发射前的脚本语法检查（不占 GPU）。
cd /mnt/f/OpenASH2605
for f in chain_lean.sh run_lean_bench.sh lean_supervise.sh run_smoke_lean.sh run_tf3_checks.sh run_timing_lean2.sh; do
  if bash -n "$f"; then echo "syntax ok   $f"; else echo "SYNTAX ERROR $f"; fi
  if head -c 3 "$f" | grep -q $'\xef\xbb\xbf'; then echo "   !! BOM in $f"; fi
  if grep -q $'\r' "$f"; then echo "   !! CR in $f"; fi
done
echo "--- stray files ---"
ls -la --time-style=long-iso './]' 2>/dev/null
echo "--- markers ---"
ls -la --time-style=long-iso /mnt/e/OpenASH_loom/ | grep -i -E '_GO|status' || echo "(no GO marker / status file yet)"
echo "--- gpu ---"
pgrep -af '[w]sl_venv/bin/python' | cut -c1-90 || echo "(no python job)"
