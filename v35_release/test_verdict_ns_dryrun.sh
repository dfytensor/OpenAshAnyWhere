#!/bin/bash
# test_verdict_ns_dryrun.sh — 用合成结果空跑 verdict_dme_ns.py 的全部分支
# 合成方式：四个归档模型取归档值本身，dme_ns 取 dme@40k 的归档值（即 Δ = 0 的"可忽略"分支）；跑完即删
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import json
NS, DMS, T1024, D80, G1 = ('full_v53dme_ns_40k', 'full_v53dms_40k', 'full_v53dme_40k_t1024', 'full_v53dme_80k', 'full_gdn_80k_fixed')
ARCH = {DMS: [12.64, 10.91, 9.79, 9.37, 9.17, 8.82, 8.72], T1024: [13.42, 11.52, 10.24, 9.76, 9.54, 9.11, 9.01],
        D80: [11.41, 9.69, 8.60, 8.20, 8.02, 7.76, 7.93], G1: [12.07, 10.15, 8.89, 8.42, 8.19, 7.70, 7.53]}
DME = [12.83, 11.05, 9.92, 9.50, 9.33, 9.09, 9.325]
vals = dict(ARCH)
vals[NS] = DME
L = [64, 128, 256, 384, 512, 1024, 2048]
R = {'A_len_ppl': {k: [[l, 0.0, p] for l, p in zip(L, v)] for k, v in vals.items()},
     'B_recall': {str(g): {k: [3.0, 4.0, 1.0] for k in vals} for g in (32, 64, 128, 256, 384)}}
json.dump(R, open('v35_release/results/longrange_results_dme_ns40k_SYNTHETIC.json', 'w', encoding='utf-8'))
print('synthetic written')
EOF
NS_RESULTS=v35_release/results/longrange_results_dme_ns40k_SYNTHETIC.json wsl_venv/bin/python -u verdict_dme_ns.py > verdict_ns_dryrun.out 2>&1
echo "verdict dry-run exit=$?"
rm -f v35_release/results/longrange_results_dme_ns40k_SYNTHETIC.json
echo "synthetic files left: $(ls v35_release/results/ | grep -c SYNTHETIC)"
grep -v -i -E "warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /" verdict_ns_dryrun.out
