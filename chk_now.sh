#!/bin/bash
# chk_now.sh — 当前后台状态一览：训练进度、验证值、GPU、后台脚本；顺带清理引号事故留下的 val 空文件
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
LOG=$ROOT/full_v53dme_ns_40k_wsl.log
echo "now: $(date '+%F %T')"
echo "=== training: last step line ==="
grep -E "step +[0-9]+ \|" "$LOG" | tail -1
echo "=== validation so far (dme_ns@40k), aligned with the dme@40k curve (every 4000 steps) ==="
grep -E "step +[0-9]+ \|" "$LOG" | tail -1 | awk '{print "last step line:", $0}'
wsl_venv/bin/python - <<'EOF'
import json, math, re
log = open('/mnt/e/OpenASH_loom/full_v53dme_ns_40k_wsl.log', encoding='utf-8', errors='replace').read()
ppls = [float(x) for x in re.findall(r'>> val [0-9.]+ \| ppl ([0-9.]+)', log)]
ref = {r['step']: math.exp(r['val_loss']) for r in json.load(
    open('/mnt/f/OpenASH2605/full_v53dme_40k_CORRUPT_o_read_L3/train_log.json', encoding='utf-8'))['log'] if 'val_loss' in r}
print('%7s %14s %16s | %s' % ('step', 'dme_ns(uniform)', 'dme@40k(spread)', 'ns vs dme'))
for i, p in enumerate(ppls):
    s = 4000 * (i + 1)
    print('%7d %14.2f %16.2f | %+6.2f%%' % (s, p, ref[s], (p / ref[s] - 1) * 100))
EOF
echo "=== GPU (util, mem, power, sm clock) ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader
echo "=== background scripts / processes ==="
pgrep -fa "after_dme_ns|run_speed|speed_bench|chain_|train_ab|after_dn" | grep -v pgrep | cut -c1-100
echo "=== stray file check ==="
if [ -f val ]; then
  echo "stray 'val' file exists ($(wc -c < val) bytes) - created by a quoting mistake, removing"
  rm -f val
else
  echo "no stray 'val' file"
fi
