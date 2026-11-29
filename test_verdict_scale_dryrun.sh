#!/bin/bash
# test_verdict_scale_dryrun.sh — 用合成结果空跑 verdict_scale.py 的全部分支（四个模型取归档的 2 epoch 值，Δ = 0），跑完即删
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import json
A, B, C, D = 'full_v53dms_160k', 'full_gdn_320k', 'full_v53dms_120k', 'full_gdn_240k'
L = [64, 128, 256, 384, 512, 1024, 2048]
dms = [11.26, 9.58, 8.50, 8.10, 7.91, 7.55, 7.45]
gdn = [11.78, 9.86, 8.60, 8.10, 7.88, 7.39, 7.22]
vals = {A: dms, B: gdn, C: dms, D: gdn}
R = {'A_len_ppl': {k: [[l, 0.0, p] for l, p in zip(L, v)] for k, v in vals.items()},
     'B_recall': {str(g): {k: [3.0, 4.0, 1.0] for k in vals} for g in (32, 64, 128, 256, 384)},
     'C_pos': {k: [2.4, 2.1, 2.1, 2.0, 2.0, 1.9, 1.9, 2.0] for k in vals}}
json.dump(R, open('v35_release/results/longrange_results_scale4ep_SYNTHETIC.json', 'w', encoding='utf-8'))
print('synthetic written')
EOF
SCALE_RESULTS=v35_release/results/longrange_results_scale4ep_SYNTHETIC.json wsl_venv/bin/python -u verdict_scale.py > verdict_scale_dryrun.out 2>&1
echo "verdict dry-run exit=$?"
rm -f v35_release/results/longrange_results_scale4ep_SYNTHETIC.json
echo "synthetic files left: $(ls v35_release/results/ | grep -c SYNTHETIC)"
grep -v -i -E 'warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /' verdict_scale_dryrun.out
