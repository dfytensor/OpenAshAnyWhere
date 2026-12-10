#!/bin/bash
# prelaunch_gm3s.sh — GM-3R 发射前的检查。
#   ①（CPU）初始化哈希回归：应为 72 个变体 0 变化（--init_seed 只是一个命令行参数，不改任何 arch 的默认初始化）
#   ②（CPU）判读脚本以 FAIR_CONTESTANT=gdnm3_s2 干跑
#   ③（CPU）GM-3R 的脚本里不得残留 GM-3 的名字（arch 名 gdnm3 与 bench 参照键 full_gdnm3_160k 除外）
#   ④（GPU）默认路径逐位不变：用 GM-3 原来的 smoke_gm3.sh（gdnm3、默认种子）再跑一遍 300 步，loss 必须与 GM-3 发射时逐位相同
#      （10.230 / 7.612 / 5.862 / 4.947；第 200 步的验证 4.5145 / 4.4706 / 4.4659）
#   ⑤（GPU）smoke_gm3s.sh（--init_seed 2025）通过，且与默认种子的数字不同（种子确实生效）
cd /mnt/f/OpenASH2605
echo "=== prelaunch_gm3s start $(date '+%F %T') ==="
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_gm|[s]moke_sm|[s]moke_lean" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
echo "######## 1. init hash ########"
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_gm3s.out 2>&1
echo "rc=$?"; grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_gm3s.out
echo "######## 2. verdict dry run with gdnm3_s2 ########"
FAIR_CONTESTANT=gdnm3_s2 wsl_venv/bin/python -u dryrun_verdict_fair.py > dryrun_verdict_gm3s.out 2>&1
echo "rc=$?"; grep -nE 'gdnm3_s2|VERDICT|Traceback|Error' dryrun_verdict_gm3s.out | cut -c1-200
echo "######## 3. leftover GM-3 names (non-comment lines; gdnm3 and full_gdnm3_160k are kept on purpose) ########"
for f in chain_gm3s.sh smoke_gm3s.sh run_gm3s_bench.sh gm3s_supervise.sh gm3s_driver.ps1; do
  n=$(grep -vE '^\s*#' "$f" | grep -E '(^|[^A-Za-z0-9_])gm3([^A-Za-z0-9_]|$)|smoke_gm3|probe_gm3|verdict_gm3|chain_gm3\.sh|gm3_status' | wc -l)
  echo "$f: $n leftover lines"
  grep -nvE '^\s*#' "$f" | grep -E '(^|:|[^A-Za-z0-9_])gm3([^A-Za-z0-9_]|$)|smoke_gm3|probe_gm3|verdict_gm3|chain_gm3\.sh|gm3_status' | cut -c1-160
done
grep -nE 'init_seed|FAIR_CONTESTANT|BENCH_KEYS=' chain_gm3s.sh smoke_gm3s.sh | cut -c1-200
echo "######## 4. default path bitwise: the original smoke_gm3.sh (gdnm3, default seed) ########"
bash smoke_gm3.sh
grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' smoke_gm3.out | cut -c1-160
ok=1
for x in 'step     1 | loss 10.230' 'step   100 | loss 7.612' 'step   200 | loss 5.862' 'step   300 | loss 4.947' 'val 4.5145 | ppl 91.33' '@ 1024: 4.4706' '@ 2048: 4.4659' 'GM3 SMOKE PASS'; do
  if grep -qF "$x" smoke_gm3.out; then echo "   same as GM-3 launch: $x"; else echo "   DIFFERS from GM-3 launch: $x"; ok=0; fi
done
echo "######## 5. smoke_gm3s.sh (init seed 2025) ########"
bash smoke_gm3s.sh
grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' smoke_gm3s.out | cut -c1-160
if grep -qF 'loss 10.230' smoke_gm3s.out; then echo "   !! seed 2025 gives the same first-step loss as seed 2024 - the seed did NOT take effect"; ok=0; else echo "   first-step loss differs from seed 2024 (seed took effect)"; fi
grep -q "GM3S SMOKE PASS" smoke_gm3s.out || ok=0
echo "=== prelaunch_gm3s done $(date '+%F %T') rc=$([ $ok -eq 1 ] && echo 0 || echo 1) ==="
[ $ok -eq 1 ]
