#!/bin/bash
# run_recall_def.sh — RECALL-终局的评测三步：bench → 判读 → 解码测试
#   训练已于 2026-12-01 19:28:38 完成（dms8@160k 终值 7.71）。19:29 的首次 bench 被 fastdata 的 SHA-256 门拦下：
#   E: 盘原缓存文件在 mtime 不变的情况下内容改变（静默损坏）。这里改用从 F: 源 zip（全量 CRC）重建到独立目录的缓存。
export FASTDATA_DIR=/mnt/e/OpenASH_loom/fastdata_rebuild
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/recall_status.txt"
fail() { echo "recall FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }
echo "recall eval rerun start: bench -> verdict -> decode $(date '+%F %T') (using the rebuilt fastdata cache; the original E: cache failed its sha256 gate at 19:29)" >> "$ST"
bash run_recall_bench.sh > probe_recall_bench.run 2>&1; rc=$?
echo "recall BENCH exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -eq 0 ] || fail C-bench
wsl_venv/bin/python -u verdict_recall.py > verdict_recall.out 2>&1; rc=$?
echo "recall VERDICT exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -eq 0 ] || fail D-verdict
DECODE_MODELS="dms8@160k:v53dms8:$ROOT/full_v53dms8_160k/model.pt" bash run_test_loom_decode.sh test_dms8_decode.out > test_dms8_decode.run 2>&1; rc=$?
echo "recall DECODE exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -eq 0 ] || fail E-decode
echo "recall chain DONE $(date '+%F %T')" >> "$ST"
