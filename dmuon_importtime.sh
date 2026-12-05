#!/bin/bash
# dmuon_importtime.sh — import dmuon 的时间都花在哪（python -X importtime），取累计耗时最大的 28 个模块
cd /mnt/f/OpenASH2605
wsl_venv/bin/python -X importtime -c "import torch; import dmuon" 2> /mnt/f/OpenASH2605/dmuon_importtime.raw > /dev/null
wsl_venv/bin/python - <<'EOF'
import re, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
rows = []
for ln in open('/mnt/f/OpenASH2605/dmuon_importtime.raw', encoding='utf-8', errors='replace'):
    m = re.match(r'import time:\s+(\d+) \|\s+(\d+) \|(\s*)(\S+)', ln)
    if m:
        rows.append((int(m.group(2)), int(m.group(1)), len(m.group(3)) // 2, m.group(4)))
rows.sort(reverse=True)
print('top cumulative import times (ms) | self (ms) | depth | module')
for c, s, d, n in rows[:28]:
    print('%8d %8d %3d %s%s' % (c // 1000, s // 1000, d, '  ' * min(d, 6), n))
EOF
echo "--- total import lines: $(wc -l < /mnt/f/OpenASH2605/dmuon_importtime.raw)"
