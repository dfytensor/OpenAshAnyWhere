#!/bin/bash
# test_verdict_dryrun.sh — 用合成结果空跑 verdict_dn.py 的全部分支（dn 条目 = dms 的拷贝，差值全为 0）
# 合成文件带 _SYNTHETIC 后缀，跑完即删；绝不能与真实结果混淆
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import json
R = json.load(open('longrange_results.json', encoding='utf-8'))
assert 'full_v53dms_80k' in R['A_len_ppl'], list(R['A_len_ppl'])
R['A_len_ppl']['full_v53dn_80k'] = [list(x) for x in R['A_len_ppl']['full_v53dms_80k']]
R['B_recall'] = {g: dict(v, full_v53dn_80k=list(v['full_v53dms_80k'])) for g, v in R['B_recall'].items()}
R['C_pos']['full_v53dn_80k'] = list(R['C_pos']['full_v53dms_80k'])
R['D_gamma']['full_v53dn_80k'] = [list(x) for x in R['D_gamma']['full_v53dms_80k']]
json.dump(R, open('v35_release/results/longrange_results_dn80k_SYNTHETIC.json', 'w', encoding='utf-8'))
print('root longrange_results.json models:', list(R['A_len_ppl']))
EOF
DN_RESULTS=v35_release/results/longrange_results_dn80k_SYNTHETIC.json wsl_venv/bin/python -u verdict_dn.py > verdict_dryrun.out 2>&1
echo "verdict dry-run exit=$?"
rm -f v35_release/results/longrange_results_dn80k_SYNTHETIC.json
ls v35_release/results/ | grep -c SYNTHETIC
grep -v -i -E "warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /" verdict_dryrun.out
