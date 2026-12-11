#!/bin/bash
# prelaunch_dys_recheck.sh — 只做比对、不占 GPU：对 prelaunch_dys.sh（2026-12-11 07:41–08:08 那一次）与 smoke_dys_ref8.sh（同日 08:1x）
#   产出的文件重新执行发射前的全部检查。背景：那一次 prelaunch 的第 4 节拿八开关路径的参照值去比六开关路径的运行
#   （L=384 的验证值 4.7988 对 4.7989），判了 DIFFERS；prelaunch_dys.sh 的第 4 节已改成同路径相比，这里按改后的口径复核已有的输出。
cd /mnt/f/OpenASH2605
ok=1
echo "######## 1. init hash ########"
grep -E 'init regression' init_regression_dys.out
grep -q 'init regression: 72 archs compared, 0 differ' init_regression_dys.out || { echo "   !! init regression is not clean"; ok=0; }
echo "######## 2. verdict dry run ########"
grep -E 'VERDICT' dryrun_verdict_dys.out
grep -q 'VERDICT: 未通过（无结果）' dryrun_verdict_dys.out || { echo "   !! dry run did not end in the no-result verdict"; ok=0; }
if grep -qE 'Traceback|Error' dryrun_verdict_dys.out; then echo "   !! traceback in the dry run"; ok=0; fi
echo "######## 3. leftover LEAN names (non-comment lines) ########"
for f in chain_dys.sh run_dys_bench.sh dys_supervise.sh dys_driver.ps1; do
  n=$(grep -vE '^\s*#' "$f" | grep -cE '(^|[^A-Za-z0-9_])lean2?([^A-Za-z0-9_]|$)|smoke_lean|probe_lean|verdict_lean|chain_lean|LEAN2_GO|lean_status|full_gdn_160k"|full_v53dx_80k')
  echo "$f: $n leftover lines"
  [ "$n" -eq 0 ] || ok=0
done
echo "######## 4a. dyR's own numeric path (six switches), seed 2024, against the step losses of the dy@80k run ########"
for x in 'step     1 | loss 10.198' 'step   100 | loss 8.757' 'step   200 | loss 6.006' 'step   300 | loss 5.322' 'DYS SMOKE PASS'; do
  if grep -qF "$x" smoke_dys_seed2024.out; then echo "   same as the dy@80k run (seed 2024): $x"; else echo "   DIFFERS from the dy@80k run: $x"; ok=0; fi
done
echo "######## 4b. the numeric path of the FAIR smoke (eight switches), seed 2024, against its seven recorded numbers ########"
for x in 'step     1 | loss 10.198' 'step   100 | loss 8.757' 'step   200 | loss 6.006' 'step   300 | loss 5.322' 'val 4.7989 | ppl 121.38' '@ 1024: 4.7781' '@ 2048: 4.7848' 'stop_after=300 reached'; do
  if grep -qF "$x" smoke_dys_ref8_train.out; then echo "   same as the FAIR smoke of dy (seed 2024, eight switches): $x"; else echo "   DIFFERS from the FAIR smoke of dy: $x"; ok=0; fi
done
echo "######## 5. smoke_dys.sh with seed 2025 ########"
grep -q "DYS SMOKE PASS" smoke_dys.out || { echo "   !! seed-2025 smoke did not pass"; ok=0; }
if grep -qF 'step     1 | loss 10.198' smoke_dys.out; then echo "   !! seed 2025 gives the same first-step loss as seed 2024"; ok=0; else echo "   first-step loss differs from seed 2024: $(grep -oE 'step +1 \| loss [0-9.]+' smoke_dys.out | head -1)"; fi
echo "=== prelaunch_dys_recheck done $(date '+%F %T') rc=$([ $ok -eq 1 ] && echo 0 || echo 1) ==="
[ $ok -eq 1 ]
