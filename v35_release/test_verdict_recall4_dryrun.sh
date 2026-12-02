#!/bin/bash
# test_verdict_recall4_dryrun.sh — 用合成结果空跑 verdict_recall4.py 的四个分支
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import json
src = json.load(open('v35_release/results/longrange_results_recall2_screen.json', encoding='utf-8'))
SB, MK, D, G = 'full_v53dsb_80k', 'full_v53dmk_80k', 'full_v53dms_80k', 'full_gdn_160k'
def mk(delta, lm_ratio):
    R = {'A_len_ppl': {k: [list(x) for x in src['A_len_ppl'][k]] for k in (MK, D, G)},
         'B_recall': {g: {k: list(v[k]) for k in (MK, D, G)} for g, v in src['B_recall'].items()},
         'C_pos': {k: list(src['C_pos'][k]) for k in (MK, D, G)}}
    R['A_len_ppl'][SB] = [[x[0], x[1], x[2] * lm_ratio] for x in src['A_len_ppl'][MK]]
    for g, v in src['B_recall'].items():
        d = delta[g]
        R['B_recall'][g][SB] = [v[MK][0], v[MK][0] + v[MK][2] + d, v[MK][2] + d]
    R['C_pos'][SB] = list(src['C_pos'][MK])
    return R
GAPS = ['32', '64', '128', '256', '384']
z = {g: 0.0 for g in GAPS}
json.dump(mk(z, 1.0), open('v35_release/results/longrange_results_recall4_dsb_SYNTH_TIE.json', 'w', encoding='utf-8'))
json.dump(mk({g: 0.3 for g in GAPS}, 0.99), open('v35_release/results/longrange_results_recall4_dsb_SYNTH_PASS.json', 'w', encoding='utf-8'))
json.dump(mk({'32': 0.3, '64': 0.2, '128': -0.1, '256': 0.0, '384': 0.05}, 1.0),
          open('v35_release/results/longrange_results_recall4_dsb_SYNTH_DOWN.json', 'w', encoding='utf-8'))
print('synthetic written')
EOF
for b in TIE PASS DOWN; do
  echo "=== $b ==="
  RECALL4_RESULTS=v35_release/results/longrange_results_recall4_dsb_SYNTH_$b.json wsl_venv/bin/python -u verdict_recall4.py 2>&1 | tail -3
  echo "exit=${PIPESTATUS[0]}"
done
echo "=== killed / no rows ==="
RECALL4_RESULTS=v35_release/results/longrange_results_recall2_screen.json wsl_venv/bin/python -u verdict_recall4.py 2>&1 | tail -3
echo "exit=${PIPESTATUS[0]}"
rm -f v35_release/results/longrange_results_recall4_dsb_SYNTH_*.json
echo "synthetic left: $(ls v35_release/results/ | grep -c SYNTH)"
echo "=== init regression (61 archs) ==="; tail -3 init_regression_dsb.out
