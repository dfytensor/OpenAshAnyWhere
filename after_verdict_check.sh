#!/bin/bash
# after_verdict_check.sh — 终局判读后的状态：RECALL-4 链是否已过前置条件与源码门；120k 检查点的召回数
cd /mnt/f/OpenASH2605
echo "=== now $(date '+%F %T') ==="
echo "=== recall4 status ==="
tail -8 /mnt/e/OpenASH_loom/recall4_status.txt
echo "=== processes ==="
pgrep -fa "chain_recall|train_ab.py|smoke_shift" | grep -v pgrep | cut -c1-90
echo "=== dsb log (if any) ==="
grep -E "params|step +[0-9]+ \||>> val|Traceback|Error|INTEGRITY" /mnt/e/OpenASH_loom/full_v53dsb_80k_wsl.log 2>/dev/null | tail -3 | cut -c1-110
echo "=== 120k checkpoints: recall gains (archived) ==="
wsl_venv/bin/python - <<'EOF'
import json, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = json.load(open('/mnt/f/OpenASH2605/v35_release/results/longrange_results_recall3_dmk.json', encoding='utf-8'))
for k in ('full_v53dmk_120k', 'full_gdn_240k', 'full_v53dms_120k'):
    print('%-18s gains %s | rep %s' % (k, ' '.join('%.3f' % R['B_recall'][g][k][2] for g in sorted(R['B_recall'], key=int)),
                                       ' '.join('%.3f' % R['B_recall'][g][k][0] for g in sorted(R['B_recall'], key=int))))
EOF
