#!/bin/bash
# run_scale_def.sh — SCALE-终局 D–F 阶段：官方 bench → 预注册判读 → 解码一致性/O(1)
#   A（GDN 320k）、B（dms 160k，2026-11-30 19:32:45 完成）、C（中途点整理）已完成。
#   2026-11-30 19:37 的首次 bench 因 bench_longrange.py 对 E: 盘 GDN 基线的 CKPT_ROOT 回退缺失而失败，已修复。
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/scale4_status.txt"
fail() { echo "scale4-D FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }
echo "scale4-D start: bench -> verdict -> decode $(date '+%F %T') (after fixing the CKPT_ROOT fallback for GDN baselines in bench_longrange.py)" >> "$ST"
bash run_scale_bench.sh > probe_scale_bench.run 2>&1; rc=$?
echo "scale4 BENCH exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -eq 0 ] || fail D-bench
wsl_venv/bin/python -u verdict_scale.py > verdict_scale.out 2>&1; rc=$?
echo "scale4 VERDICT exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -eq 0 ] || fail E-verdict
DECODE_MODELS="dms@160k:v53dms:$ROOT/full_v53dms_160k/model.pt" bash run_test_loom_decode.sh test_dms160k_decode.out > test_dms160k_decode.run 2>&1; rc=$?
echo "scale4 DECODE exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -eq 0 ] || fail F-decode
echo "scale4-D chain DONE $(date '+%F %T')" >> "$ST"
