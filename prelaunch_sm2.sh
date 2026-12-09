#!/bin/bash
# prelaunch_sm2.sh — SM-2 发射前的 CPU 检查（不占 GPU）：初始化哈希回归登记两个新变体（v53dw / v53zd），并核对参数数目。
cd /mnt/f/OpenASH2605
echo "=== prelaunch_sm2 start $(date '+%F %T') ==="
echo "######## 1. init hash: before registering v53dw / v53zd ########"
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_sm2_a.out 2>&1
echo "rc=$?"
grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_sm2_a.out
n_new=$(grep -c 'NEW' init_regression_sm2_a.out)
n_bad=$(grep -cE 'MISSING|CHANGED' init_regression_sm2_a.out)
if [ "$n_new" = "2" ] && [ "$n_bad" = "0" ] && grep -q 'NEW      v53dw ' init_regression_sm2_a.out && grep -q 'NEW      v53zd ' init_regression_sm2_a.out; then
  echo "######## 2. register ########"
  wsl_venv/bin/python -u init_regression.py save init_baseline.json
  echo "######## 3. init hash: after registering ########"
  wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_sm2_b.out 2>&1
  echo "rc=$?"
  grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_sm2_b.out
  sha256sum init_baseline.json
  echo "######## 4. params of the two new archs (expected 105002717 / 95172317) ########"
  wsl_venv/bin/python - <<'EOF'
import json
b = json.load(open('init_baseline.json', encoding='utf-8'))
for k, exp in (('v53dw', 105002717), ('v53zd', 95172317)):
    n = b[k].get('params')
    print('%-6s params %s expected %d -> %s  sha %s' % (k, n, exp, 'PASS' if n == exp else 'FAIL', b[k].get('sha256', '')[:16]))
print('gdnm3 still registered: %s (%s params)' % ('gdnm3' in b, b.get('gdnm3', {}).get('params')))
EOF
else
  echo "NOT REGISTERED: unexpected state before registering (NEW=$n_new, MISSING/CHANGED=$n_bad)"
  exit 4
fi
echo "=== prelaunch_sm2 done $(date '+%F %T') ==="
