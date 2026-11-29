#!/bin/bash
# diag_9p_latency.sh — 9p 单次请求延迟实测：对 /mnt/f 上同一批文件做 200 次 stat，与 Linux 原生文件系统对照
cd /mnt/f/OpenASH2605
echo "now: $(date '+%F %T')"
echo "=== 200 x stat on /mnt/f (9p) ==="
( time ( for i in $(seq 200); do stat -c %s /mnt/f/OpenASH2605/train_ab.py > /dev/null; done ) ) 2>&1 | grep real
echo "=== 200 x stat on /mnt/e (9p) ==="
( time ( for i in $(seq 200); do stat -c %s /mnt/e/OpenASH_loom/dn_status.txt > /dev/null; done ) ) 2>&1 | grep real
echo "=== 200 x open+read of 20 python files in transformers/models (9p, like the stuck import) ==="
D=/mnt/f/OpenASH2605/wsl_venv/lib/python3.12/site-packages/transformers/models
( time ( for i in $(seq 10); do for f in $(ls $D/*/*.py 2>/dev/null | head -20); do cat "$f" > /dev/null; done; done ) ) 2>&1 | grep real
echo "=== file count under transformers/models: $(find $D -type f 2>/dev/null | wc -l) ==="
echo "=== dms process: rchar now $(grep rchar /proc/$(pgrep -f 'train_ab.py --arch v53dms' | head -1)/io | awk '{print $2}') | log bytes $(stat -c %s /mnt/e/OpenASH_loom/full_v53dms_160k_wsl.log) ==="
