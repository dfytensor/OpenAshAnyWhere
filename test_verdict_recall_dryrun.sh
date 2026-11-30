#!/bin/bash
# test_verdict_recall_dryrun.sh — 用合成结果空跑 verdict_recall.py 的全部分支
#   合成方式：dms8 取 dms 的归档值（4 epoch 与 3 epoch），GDN/dms 取 SCALE 终局结果文件；跑完即删
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import json
src = json.load(open('v35_release/results/longrange_results_scale4ep.json', encoding='utf-8'))
A, B, C, A3, B3, C3 = 'full_v53dms8_160k', 'full_gdn_320k', 'full_v53dms_160k', 'full_v53dms8_120k', 'full_gdn_240k', 'full_v53dms_120k'
R = {'A_len_ppl': {B: src['A_len_ppl'][B], C: src['A_len_ppl'][C], B3: src['A_len_ppl'][B3], C3: src['A_len_ppl'][C3],
                   A: [list(x) for x in src['A_len_ppl'][C]], A3: [list(x) for x in src['A_len_ppl'][C3]]},
     'B_recall': {}, 'C_pos': {B: src['C_pos'][B], C: src['C_pos'][C], A: list(src['C_pos'][C]), A3: list(src['C_pos'][C3]), B3: src['C_pos'][B3], C3: src['C_pos'][C3]}}
for g, v in src['B_recall'].items():
    R['B_recall'][g] = {B: list(v[B]), C: list(v[C]), A: list(v[C]), B3: list(v[B3]), C3: list(v[C3]), A3: list(v[C3])}
json.dump(R, open('v35_release/results/longrange_results_recall_dms8_SYNTHETIC.json', 'w', encoding='utf-8'))
print('synthetic written')
EOF
RECALL_RESULTS=v35_release/results/longrange_results_recall_dms8_SYNTHETIC.json wsl_venv/bin/python -u verdict_recall.py > verdict_recall_dryrun.out 2>&1
echo "verdict dry-run exit=$?"
rm -f v35_release/results/longrange_results_recall_dms8_SYNTHETIC.json
echo "synthetic files left: $(ls v35_release/results/ | grep -c SYNTHETIC)"
grep -v -i -E 'warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /' verdict_recall_dryrun.out | tail -16
