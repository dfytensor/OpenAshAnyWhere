#!/bin/bash
# test_verdict_recall2_dryrun.sh — 用合成结果空跑 verdict_recall2.py（dsk/dmk 取 dms@80k 的归档行），并测试"一个变体被守门终止"的分支
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import json
src = json.load(open('longrange_results.json', encoding='utf-8'))
SK, MK, D, G = 'full_v53dsk_80k', 'full_v53dmk_80k', 'full_v53dms_80k', 'full_gdn_160k'
D0, G0 = 'full_v53dms_160k', 'full_gdn_320k'          # 借用现有的两行当对照（只测脚本分支）
R = {'A_len_ppl': {D: [list(x) for x in src['A_len_ppl'][D0]], G: [list(x) for x in src['A_len_ppl'][G0]], SK: [list(x) for x in src['A_len_ppl'][D0]], MK: [list(x) for x in src['A_len_ppl'][D0]]},
     'B_recall': {g: {D: list(v[D0]), G: list(v[G0]), SK: list(v[D0]), MK: list(v[D0])} for g, v in src['B_recall'].items()},
     'C_pos': {k: list(src['C_pos'][D0]) for k in (SK, MK, D)} | {G: list(src['C_pos'][G0])}}
json.dump(R, open('v35_release/results/longrange_results_recall2_screen_SYNTHETIC.json', 'w', encoding='utf-8'))
# 第二份：缺少 dmk（模拟被守门终止）
R2 = json.loads(json.dumps(R))
for sec in ('A_len_ppl', 'B_recall', 'C_pos'):
    R2[sec].pop(MK, None)
json.dump(R2, open('v35_release/results/longrange_results_recall2_screen_SYNTHETIC2.json', 'w', encoding='utf-8'))
print('synthetic written')
EOF
echo "=== both present ==="
RECALL2_RESULTS=v35_release/results/longrange_results_recall2_screen_SYNTHETIC.json wsl_venv/bin/python -u verdict_recall2.py > verdict_recall2_dryrun.out 2>&1; echo "exit=$?"
RECALL2_RESULTS=v35_release/results/longrange_results_recall2_screen_SYNTHETIC.json wsl_venv/bin/python - <<'EOF'
import ast, re, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
src = open('/mnt/f/OpenASH2605/verdict_recall2.py', encoding='utf-8').read()
spec = re.compile(r'(?<!%)%[-+ #0]*\d*(?:\.\d+)?[diouxXeEfFgGcrsa%]')
bad = 0
for node in ast.walk(ast.parse(src)):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
        k = len([m for m in spec.finditer(node.left.value) if m.group(0) != '%%'])
        try:
            node.left.value % tuple([0.0] * k)
        except Exception as e:
            bad += 1; print('BAD FORMAT line', node.lineno, type(e).__name__)
print('format strings: bad =', bad)
EOF
echo "=== dmk missing (killed) ==="
RECALL2_RESULTS=v35_release/results/longrange_results_recall2_screen_SYNTHETIC2.json wsl_venv/bin/python -u verdict_recall2.py > verdict_recall2_dryrun2.out 2>&1; echo "exit=$?"
rm -f v35_release/results/longrange_results_recall2_screen_SYNTHETIC.json v35_release/results/longrange_results_recall2_screen_SYNTHETIC2.json
echo "synthetic left: $(ls v35_release/results/ | grep -c SYNTHETIC)"
grep -c . verdict_recall2_dryrun.out verdict_recall2_dryrun2.out
