#!/bin/bash
# prelaunch_dyi.sh — dyi 发射前的检查。
#   ①（CPU）初始化哈希回归：73 个变体 0 变化（v53dyi 已收录进基线）
#   ②（CPU）判读脚本干跑（DYI_ROOT 指向空目录 → 必须打印「未通过（无结果）」而不是崩溃）
#   ③（CPU）dyi 的脚本里不得残留 dyR 的名字，也不得有 --init_seed
#   ④（CPU）链里的每一个 bench 键都必须在官方 bench（bench_longrange.py）与逐位置探针（probe_pos2048.py）两张映射表里
#      ——dyR 的链就是在后一张映射表上失败的
#   ⑤（CPU）默认路径的逐位回归与新开关的功能检查是在当前的源码上跑的：输出文件必须比源码新，且全部 PASS
#   ⑥（GPU）smoke_dyi.sh（单元测试 + 300 步训练，默认种子 2024）通过；记下前几步的 loss（dy 是 10.198 / 8.757 / 6.006 / 5.322）
#   ⑦（GPU）ab_idshare.py：v53dy 对 v53dyi 的全精度 A/B（300 步）——冒烟里两者前 300 步的 loss 三位小数全同，只证明 |差| < 0.001；
#      这里要求同一个模型重复一步逐位相同、第 1 步至少一个梯度张量不同、第 300 步 loss 不再逐位相同（开关在训练图里起作用）
#   --cpu-only：不重跑 ⑥（冒烟已在这份源码上跑过：输出必须比源码新且 PASS），其余全跑。
#   记录文件 prelaunch_dyi.out 与真实退出码由 run_prelaunch_dyi.sh 写（含 $? 的命令不要经 `wsl -e bash -c` 传）。
cd /mnt/f/OpenASH2605
echo "=== prelaunch_dyi start $(date '+%F %T') ==="
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_|[s]moke_dyi" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
ok=1
echo "######## 1. init hash ########"
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_dyi.out 2>&1
grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_dyi.out
grep -q 'init regression: 73 archs compared, 0 differ' init_regression_dyi.out || { echo "   !! init regression is not clean"; ok=0; }
echo "######## 2. verdict dry run ########"
mkdir -p _dyi_empty_root
DYI_ROOT=/mnt/f/OpenASH2605/_dyi_empty_root wsl_venv/bin/python -u verdict_dyi.py > dryrun_verdict_dyi.out 2>&1
rmdir _dyi_empty_root
grep -E 'VERDICT' dryrun_verdict_dyi.out
grep -q 'VERDICT: 未通过（无结果）' dryrun_verdict_dyi.out || { echo "   !! dry run did not end in the no-result verdict"; ok=0; }
if grep -qE 'Traceback|Error' dryrun_verdict_dyi.out; then echo "   !! traceback in the dry run"; ok=0; fi
echo "######## 3. leftover dyR names (non-comment lines) ########"
# the 40k gate reads dmn@80k's log on purpose (the same line as dy and dyR); smoke_dyi.sh takes the seed as an argument on purpose
for f in chain_dyi.sh run_dyi_bench.sh dyi_supervise.sh dyi_driver.ps1; do
  n=$(grep -vE '^\s*#' "$f" | grep -cE '(^|[^A-Za-z0-9_])dys([^A-Za-z0-9_]|$)|smoke_dys|probe_dys|verdict_dys|chain_dys|DYS_GO|dys_status|dyR|init_seed|full_v53dmn_80k["'"'"',]')
  echo "$f: $n leftover lines"
  [ "$n" -eq 0 ] || { grep -nvE '^\s*#' "$f" | grep -E '(^|[^A-Za-z0-9_])dys([^A-Za-z0-9_]|$)|smoke_dys|probe_dys|verdict_dys|chain_dys|DYS_GO|dys_status|dyR|init_seed|full_v53dmn_80k["'"'"',]' | cut -c1-160; ok=0; }
done
n=$(grep -vE '^\s*#' smoke_dyi.sh | grep -cE '(^|[^A-Za-z0-9_])dys([^A-Za-z0-9_]|$)|smoke_dys|DYS_GO|dys_status|dyR')
echo "smoke_dyi.sh: $n leftover lines (init_seed is its own argument and is expected)"
[ "$n" -eq 0 ] || ok=0
grep -nE 'BENCH_KEYS=|train_arm dyi|--arch "\$arch"|DYI_GO|verdict_dyi|bash smoke_dyi' chain_dyi.sh | cut -c1-200
echo "######## 4. every bench key is in both mapping tables ########"
# bench_longrange.py loads GDN checkpoints in a dedicated `full_gdn` prefix branch and everything else through ARCH_MAP
KEYS=$(grep -oE '^BENCH_KEYS="[^"]*"' chain_dyi.sh | sed -E 's/BENCH_KEYS="//; s/"$//')
echo "keys: $KEYS"
for k in $(echo "$KEYS" | tr ',' ' '); do
  a=$(grep -cE "['\"]$k['\"]\s*,\s*['\"][a-z0-9_]+['\"]" bench_longrange.py)
  case "$k" in full_gdn*) g=$(grep -cE "key\.startswith\('full_gdn'\)" bench_longrange.py) ;; *) g=0 ;; esac
  b=$(grep -cE "['\"]$k['\"]\s*:\s*['\"][a-z0-9_]+['\"]" probe_pos2048.py)
  echo "   $k: bench_longrange.py $a (prefix branch $g) | probe_pos2048.py $b"
  { [ "$a" -ge 1 ] || [ "$g" -ge 1 ]; } && [ "$b" -ge 1 ] || ok=0
done
echo "######## 5. regression and functional checks are newer than the sources and all PASS ########"
for src in open_ash_v3.py train_ab.py fla_pack.py; do
  for out in regress_idshare_default.out regress_idshare_tf3.out test_idshare.out; do
    if [ "$src" -nt "$out" ]; then echo "   !! $src is newer than $out"; ok=0; fi
  done
done
grep -c 'BITWISE IDENTICAL' regress_idshare_default.out regress_idshare_tf3.out
grep -E 'IDSHARE REGRESSION' regress_idshare_default.out regress_idshare_tf3.out
grep -E 'IDSHARE TEST' test_idshare.out
grep -q 'IDSHARE REGRESSION: PASS' regress_idshare_default.out && grep -q 'IDSHARE REGRESSION: PASS' regress_idshare_tf3.out && grep -q 'IDSHARE TEST PASS' test_idshare.out || { echo "   !! a check did not pass"; ok=0; }
echo "######## 6. smoke_dyi.sh (unit tests + 300 steps, default seed 2024) ########"
if [ "$1" == "--cpu-only" ]; then
  # the smoke has already been run on this source state: it must be newer than the sources and have passed
  for src in open_ash_v3.py train_ab.py; do
    if [ "$src" -nt smoke_dyi.out ]; then echo "   !! $src is newer than smoke_dyi.out - run the smoke again"; ok=0; fi
  done
else
  bash smoke_dyi.sh
fi
grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' smoke_dyi.out | cut -c1-160
grep -q "DYI SMOKE PASS" smoke_dyi.out || ok=0
echo "######## 7. full-precision A/B on the training graph (v53dy vs v53dyi, 300 steps) ########"
for src in open_ash_v3.py train_ab.py fla_pack.py; do
  if [ "$src" -nt ab_idshare.out ]; then echo "   !! $src is newer than ab_idshare.out"; ok=0; fi
done
grep -E '初始权重|数值路径|重复一步|第 1 步|第 300 步|IDSHARE A/B' ab_idshare.out
grep -q 'IDSHARE A/B PASS' ab_idshare.out || { echo "   !! the A/B did not pass"; ok=0; }
echo "=== prelaunch_dyi done $(date '+%F %T') rc=$([ $ok -eq 1 ] && echo 0 || echo 1) ==="
[ $ok -eq 1 ]
