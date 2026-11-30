#!/bin/bash
# chk_bench_fail.sh — SCALE bench 失败原因：run 脚本输出、bench 输出尾部（过滤编译噪声）、产物与 GPU 现状
cd /mnt/f/OpenASH2605
echo "now: $(date '+%F %T')"
echo "=== probe_scale_bench.run ==="; cat probe_scale_bench.run 2>/dev/null | cut -c1-200
echo "=== probe_scale_bench.out: bytes $(stat -c %s probe_scale_bench.out 2>/dev/null), filtered tail ==="
grep -v -i -E 'warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /|_warn_once|\^~|note:' probe_scale_bench.out 2>/dev/null | tail -40 | cut -c1-230
echo "=== GPU / procs ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
pgrep -fa "chain_scale4|bench_longrange|train_ab.py|train_gdn160k" | grep -v pgrep | cut -c1-80
echo "=== E: checkpoints for the matchup ==="; ls -la /mnt/e/OpenASH_loom/full_gdn_240k /mnt/e/OpenASH_loom/full_gdn_320k/model.pt /mnt/e/OpenASH_loom/full_v53dms_120k /mnt/e/OpenASH_loom/full_v53dms_160k/model.pt 2>&1 | cut -c1-120
