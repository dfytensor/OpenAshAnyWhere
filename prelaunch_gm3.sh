#!/bin/bash
# prelaunch_gm3.sh — GM-3 发射前的 CPU 检查（不占 GPU，可与别的 GPU 任务并行）：
#   ① 初始化哈希回归：登记 gdnm3 之前应当「只有 gdnm3 一个 NEW、0 个不同」；登记之后 0 个 NEW、0 个不同
#   ② 判读脚本以 FAIR_CONTESTANT=gdnm3 干跑（假数据只走流程）
cd /mnt/f/OpenASH2605
echo "=== prelaunch_gm3 start $(date '+%F %T') ==="
echo "######## 1. init hash: before registering gdnm3 ########"
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_gm3_a.out 2>&1
echo "rc=$?"
grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_gm3_a.out
n_new=$(grep -c 'NEW' init_regression_gm3_a.out)
n_bad=$(grep -cE 'MISSING|CHANGED' init_regression_gm3_a.out)
if [ "$n_new" = "1" ] && [ "$n_bad" = "0" ] && grep -q 'NEW      gdnm3 ' init_regression_gm3_a.out; then
  echo "######## 2. register gdnm3 ########"
  wsl_venv/bin/python -u init_regression.py save init_baseline.json
  echo "######## 3. init hash: after registering ########"
  wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_gm3_b.out 2>&1
  echo "rc=$?"
  grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_gm3_b.out
  sha256sum init_baseline.json
else
  echo "NOT REGISTERED: unexpected state before registering (NEW=$n_new, MISSING/CHANGED=$n_bad)"
  exit 4
fi
echo "######## 4. verdict dry run with gdnm3 ########"
FAIR_CONTESTANT=gdnm3 wsl_venv/bin/python -u dryrun_verdict_fair.py > dryrun_verdict_gm3.out 2>&1
echo "rc=$?"
grep -nE 'gdnm3|gdnm2|VERDICT|判据|Traceback|Error' dryrun_verdict_gm3.out | cut -c1-220
echo "######## 5. leftover GM-2 names in the GM-3 scripts (non-comment lines) ########"
for f in chain_gm3.sh smoke_gm3.sh run_gm3_bench.sh gm3_supervise.sh gm3_driver.ps1; do
  echo "$f: $(grep -vE '^\s*#' "$f" | grep -cE 'gm2|gdnm2|GM2' ) lines mention gm2 (allowed: the gm2@160k reference key in chain_gm3.sh)"
done
grep -nE 'gm2|gdnm2|GM2' chain_gm3.sh | grep -vE '^\s*[0-9]+:\s*#' | cut -c1-200
echo "=== prelaunch_gm3 done $(date '+%F %T') ==="
