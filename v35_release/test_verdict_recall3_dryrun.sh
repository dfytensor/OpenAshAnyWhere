#!/bin/bash
# test_verdict_recall3_dryrun.sh — 用合成结果空跑 verdict_recall3.py 的两个分支（不通过 / 通过）
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import json
src = json.load(open('v35_release/results/longrange_results_recall_dms8.json', encoding='utf-8'))
A, B, C = 'full_v53dmk_160k', 'full_gdn_320k', 'full_v53dms_160k'
A3, B3, C3 = 'full_v53dmk_120k', 'full_gdn_240k', 'full_v53dms_120k'
S0, S3 = 'full_v53dms_160k', 'full_v53dms_120k'
def mk(boost_gain, lm_ratio):
    R = {'A_len_ppl': {B: [list(x) for x in src['A_len_ppl'][B]], C: [list(x) for x in src['A_len_ppl'][C]],
                       B3: [list(x) for x in src['A_len_ppl'][B3]], C3: [list(x) for x in src['A_len_ppl'][C3]]},
         'B_recall': {}, 'C_pos': {B: list(src['C_pos'][B]), C: list(src['C_pos'][C])}}
    R['A_len_ppl'][A] = [[x[0], x[1], x[2] * lm_ratio] for x in src['A_len_ppl'][S0]]
    R['A_len_ppl'][A3] = [[x[0], x[1], x[2] * lm_ratio] for x in src['A_len_ppl'][S3]]
    for g, v in src['B_recall'].items():
        R['B_recall'][g] = {B: list(v[B]), C: list(v[C]), B3: list(v[B3]), C3: list(v[C3]),
                            A: [v[S0][0], v[S0][0] + v[S0][2] + boost_gain, v[S0][2] + boost_gain],
                            A3: [v[S3][0], v[S3][0] + v[S3][2] + boost_gain, v[S3][2] + boost_gain]}
    R['C_pos'][A] = list(src['C_pos'][S0])
    return R
json.dump(mk(0.0, 1.0), open('v35_release/results/longrange_results_recall3_dmk_SYNTH.json', 'w', encoding='utf-8'))
json.dump(mk(0.3, 0.97), open('v35_release/results/longrange_results_recall3_dmk_SYNTH_PASS.json', 'w', encoding='utf-8'))
print('synthetic written')
EOF
echo "=== fail branch (dmk := dms rows) ==="
RECALL3_RESULTS=v35_release/results/longrange_results_recall3_dmk_SYNTH.json wsl_venv/bin/python -u verdict_recall3.py > verdict_recall3_dryrun.out 2>&1; echo "exit=$?"
echo "=== pass branch (gain +0.3, ppl x0.97) ==="
RECALL3_RESULTS=v35_release/results/longrange_results_recall3_dmk_SYNTH_PASS.json wsl_venv/bin/python -u verdict_recall3.py > verdict_recall3_dryrun2.out 2>&1; echo "exit=$?"
rm -f v35_release/results/longrange_results_recall3_dmk_SYNTH.json v35_release/results/longrange_results_recall3_dmk_SYNTH_PASS.json
echo "synthetic left: $(ls v35_release/results/ | grep -c SYNTH)"
echo "=== fail tail ==="; tail -12 verdict_recall3_dryrun.out
echo "=== pass tail ==="; tail -12 verdict_recall3_dryrun2.out
