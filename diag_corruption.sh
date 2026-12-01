#!/bin/bash
# diag_corruption.sh — E: 盘 fastdata 缓存文件完整性事故诊断：索引记录、三次哈希是否稳定、文件属性
F=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt
echo "now: $(date '+%F %T')"
echo "=== file ==="; stat -c '%s bytes | mtime %y | ctime %z' "$F"
echo "=== fastdata index entry ==="
wsl_venv/bin/python - <<'EOF'
import json
e = json.load(open('/mnt/e/OpenASH_loom/fastdata/index.json', encoding='utf-8'))
for k, v in e.items():
    print(' ', k)
    for kk, vv in v.items():
        print('    %-14s %s' % (kk, vv if len(str(vv)) < 60 else str(vv)[:40] + '...'))
EOF
echo "=== sha256 of the flat file, three independent reads ==="
for i in 1 2 3; do sha256sum "$F" | cut -c1-32; done
echo "=== other files in the fastdata dir ==="; ls -la --time-style=+%F_%T /mnt/e/OpenASH_loom/fastdata/ | tail -n +2 | cut -c1-110
echo "=== checkpoints produced today (size, mtime) ==="
ls -la --time-style=+%F_%T /mnt/e/OpenASH_loom/full_v53dms8_160k/ | tail -n +2 | cut -c1-110
