#!/bin/bash
# run_test_loom_decode.sh [out_name] — 解码一致性 + O(1) 证据
# 被测模型由环境变量 DECODE_MODELS 指定（"tag:arch:path;tag:arch:path"），默认 dml/dmq@80k
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${1:-test_loom_decode.out}
wsl_venv/bin/python -u test_loom_decode.py > "$OUT" 2>&1
echo "exit=$?"
grep -E "显存|数据流|窗口@|O\(1\)|解码 @ctx|LOOM DECODE|OutOfMemoryError" "$OUT"
grep -A3 "OutOfMemoryError" "$OUT" | head -4
