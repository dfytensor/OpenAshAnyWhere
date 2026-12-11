#!/bin/bash
# prelaunch_dys.sh — dyR 发射前的检查。
#   ①（CPU）初始化哈希回归：应为 0 变化（dyR 没有改任何模型代码，只是 --init_seed 2025）
#   ②（CPU）判读脚本干跑（DYS_ROOT 指向空目录 → 必须打印「未通过（无结果）」而不是崩溃）
#   ③（CPU）dyR 的脚本里不得残留 LEAN-2 的名字
#   ④（GPU）默认路径逐位不变，同路径相比：
#      4a dyR 自己的数值路径（六开关，chain_lean2.sh）以种子 2024 跑 300 步，四步 loss 必须与 dy@80k 训练日志相同（10.198 / 8.757 / 6.006 / 5.322）；
#      4b FAIR 冒烟的数值路径（八开关）以种子 2024 跑 300 步，七个数字必须与 smoke_fair_v53dy.out 逐位相同（10.198 / 8.757 / 6.006 / 5.322；
#         第 200 步的验证 4.7989 / 4.7781 / 4.7848）。
#      （第一次运行时 4 拿八开关的参照值去比六开关的运行，L=384 的验证值 4.7988 对 4.7989 被判 DIFFERS；那是我取错了参照路径。）
#   ⑤（GPU）smoke_dys.sh（--init_seed 2025）通过，且首步 loss 与种子 2024 不同（种子确实生效）
cd /mnt/f/OpenASH2605
echo "=== prelaunch_dys start $(date '+%F %T') ==="
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[s]moke_gm|[s]moke_sm|[s]moke_lean|[s]moke_dys" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
echo "######## 1. init hash ########"
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_dys.out 2>&1
echo "rc=$?"; grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_dys.out
echo "######## 2. verdict dry run ########"
mkdir -p /mnt/f/OpenASH2605/_dys_empty_root
DYS_ROOT=/mnt/f/OpenASH2605/_dys_empty_root wsl_venv/bin/python -u verdict_dys.py > dryrun_verdict_dys.out 2>&1
echo "rc=$?"; grep -nE 'VERDICT|Traceback|Error' dryrun_verdict_dys.out | cut -c1-200
rmdir /mnt/f/OpenASH2605/_dys_empty_root
echo "######## 3. leftover LEAN names (non-comment lines) ########"
# the generated files must not carry any LEAN-2 name; smoke_dys.sh reuses smoke_lean.py for the unit tests on purpose
for f in chain_dys.sh run_dys_bench.sh dys_supervise.sh dys_driver.ps1; do
  n=$(grep -vE '^\s*#' "$f" | grep -E '(^|[^A-Za-z0-9_])lean2?([^A-Za-z0-9_]|$)|smoke_lean|probe_lean|verdict_lean|chain_lean|LEAN2_GO|lean_status|full_gdn_160k"|full_v53dx_80k' | wc -l)
  echo "$f: $n leftover lines"
  grep -nvE '^\s*#' "$f" | grep -E '(^|[^A-Za-z0-9_])lean2?([^A-Za-z0-9_]|$)|smoke_lean|probe_lean|verdict_lean|chain_lean|LEAN2_GO|lean_status|full_gdn_160k"|full_v53dx_80k' | cut -c1-160
done
echo "hand-written files, lines mentioning lean (for the eye; smoke_lean.py is the shared unit test):"
grep -nE 'lean' smoke_dys.sh verdict_dys.py | grep -vE '^\S+:\s*#' | cut -c1-160
grep -nE 'init_seed|BENCH_KEYS=|verdict_dys|smoke_dys|DYS_GO' chain_dys.sh | cut -c1-200
echo "######## 4. default path bitwise (like with like: each numeric path against a record produced on that same path) ########"
echo "--- 4a. dyR's own numeric path (six switches, chain_lean2.sh), seed 2024: the step losses of the dy@80k run ---"
bash smoke_dys.sh 2024
cp smoke_dys.out smoke_dys_seed2024.out
grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' smoke_dys.out | cut -c1-160
ok=1
for x in 'step     1 | loss 10.198' 'step   100 | loss 8.757' 'step   200 | loss 6.006' 'step   300 | loss 5.322' 'DYS SMOKE PASS'; do
  if grep -qF "$x" smoke_dys.out; then echo "   same as the dy@80k run (seed 2024): $x"; else echo "   DIFFERS from the dy@80k run: $x"; ok=0; fi
done
echo "--- 4b. the numeric path of the FAIR smoke (eight switches), seed 2024: its seven recorded numbers ---"
# the FAIR reference (smoke_fair_v53dy.out) was produced with eight switches; on the six-switch path the L=384 validation came out
# 4.7988 instead of 4.7989 in the first run of this check, so the reference is only comparable on its own path
bash smoke_dys_ref8.sh > smoke_dys_ref8.out 2>&1
grep -E 'step +(1|100|200|300) \||>> val|stop_after|Traceback|Error' smoke_dys_ref8_train.out | tail -9 | cut -c1-160
for x in 'step     1 | loss 10.198' 'step   100 | loss 8.757' 'step   200 | loss 6.006' 'step   300 | loss 5.322' 'val 4.7989 | ppl 121.38' '@ 1024: 4.7781' '@ 2048: 4.7848' 'stop_after=300 reached'; do
  if grep -qF "$x" smoke_dys_ref8_train.out; then echo "   same as the FAIR smoke of dy (seed 2024, eight switches): $x"; else echo "   DIFFERS from the FAIR smoke of dy: $x"; ok=0; fi
done
echo "######## 5. smoke_dys.sh (init seed 2025) ########"
bash smoke_dys.sh 2025
grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' smoke_dys.out | cut -c1-160
if grep -qF 'step     1 | loss 10.198' smoke_dys.out; then echo "   !! seed 2025 gives the same first-step loss as seed 2024 - the seed did NOT take effect"; ok=0; else echo "   first-step loss differs from seed 2024 (seed took effect)"; fi
grep -q "DYS SMOKE PASS" smoke_dys.out || ok=0
echo "=== prelaunch_dys done $(date '+%F %T') rc=$([ $ok -eq 1 ] && echo 0 || echo 1) ==="
[ $ok -eq 1 ]
