#!/bin/bash
# run_dryrun_sm.sh — verdict_sm.py 的干跑 + 核对链里守门线的取法（都对 dy@80k 的日志）。CPU。
cd /mnt/f/OpenASH2605
wsl_venv/bin/python dryrun_verdict_sm.py 2>&1 | tail -16
echo "--- 40k gate line for dz (from dy@80k log) ---"
grep -A1 -E "step +40000 \|" /mnt/e/OpenASH_loom/full_v53dy_80k_wsl.log | grep -E ">> val" | tail -1
grep -A1 -E "step +40000 \|" /mnt/e/OpenASH_loom/full_v53dy_80k_wsl.log | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/' | awk '{printf "line %.3f\n", $1 * 1.05}'
echo "--- stage-1 script on the real dy log against itself (must print +0.000) ---"
wsl_venv/bin/python - <<'EOF'
import json, math
E = '/mnt/e/OpenASH_loom/'
c = {int(r['step']): float(r['val_loss']) for r in json.load(open(E + 'full_v53dy_80k/train_log.json', encoding='utf-8'))['log'] if 'val_loss' in r}
last = [56000, 64000, 72000, 80000]
print('%.3f' % ((math.exp(sum(c[s] - c[s] for s in last) / len(last)) - 1) * 100), '| points present:', all(s in c for s in last))
EOF
