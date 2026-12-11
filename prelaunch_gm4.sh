#!/bin/bash
# prelaunch_gm4.sh — GM-4 发射前的检查。
#   ①（CPU，后台，约 7 分钟）初始化哈希：update_init_baseline_gm4.sh 把 gdnm4 收进基线——只多这一条、其余 0 变化，且 gdnm4 的哈希 == gdnm3 的（同初始权重）
#   ②（CPU）判读干跑：verdict_fair.py 以 FAIR_CONTESTANT=gdnm4 指向空目录 → 「未通过（无结果）」；dryrun_verdict_fair.py（假数据走流程）无 Traceback；
#      verdict_gm4_extra.py 无结果 → 「未通过（无结果）」且退出码 1
#   ③（CPU）GM-4 的脚本里不得残留 GM-3 的名字（chain 的 BENCH_KEYS 里两个 GM-3 参照键除外），也不得有 --init_seed（GM-4 用默认种子 2024）
#   ④（CPU）bench 的每一个键都解析到正确的架构——按加载器的真实规则（ARCH_MAP 第一个前缀命中者胜，其次才是 full_gdn 前缀分支）。
#      没登记的 full_gdnm4_160k 不会报错，会被前缀分支当成纯 GDN 加载（静默出错），所以参赛键与 GM 参照键都必须在 ARCH_MAP 里；
#      所有键都必须在 probe_pos2048.py 的 ARCH_OF 里（dyR 的链就是在后一张表上失败的）
#   ⑤（CPU）40k 守门线 = 8.526（与链里同一套算法）
#   ⑥（GPU，约 4 分钟）默认路径逐位不变：GM-3 原来的 smoke_gm3.sh（gdnm3、默认种子 2024）的七个数字与 GM-3 发射时逐位相同
#   ⑦（GPU，约 1 分钟）ab_gm4.py：gdnm3 对 gdnm4 的全精度 A/B（开关在训练图里起作用）
#   ⑧（GPU，约 4 分钟）smoke_gm4.sh（单元测试 + 300 步训练）通过
#   --cpu-only：不重跑 ⑥⑦⑧（它们必须已在这份源码上跑过：输出比源码新且 PASS）。
#   记录文件 prelaunch_gm4.out 与真实退出码由 run_prelaunch_gm4.sh 写（含 $? 的命令不要经 `wsl -e bash -c` 传）。
cd /mnt/f/OpenASH2605
echo "=== prelaunch_gm4 start $(date '+%F %T') args: $* ==="
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_|[s]moke_gm|[s]moke_dyi|[s]moke_dys" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
CPU_ONLY=0; [ "$1" == "--cpu-only" ] && CPU_ONLY=1
ok=1
SRCS="train_ab.py baseline_gdn_mem.py test_gdn_mem.py open_ash_v3.py bench_longrange.py probe_pos2048.py"

echo "######## 1. init hash (CPU; runs in the background) ########"
bash update_init_baseline_gm4.sh > init_baseline_gm4.out 2>&1 &
CPU_PID=$!

echo "######## 2. verdict dry runs ########"
mkdir -p _gm4_empty_root
FAIR_ROOT=/mnt/f/OpenASH2605/_gm4_empty_root FAIR_CONTESTANT=gdnm4 wsl_venv/bin/python -u verdict_fair.py > dryrun_gm4_noresult.out 2>&1
echo "verdict_fair.py (no result): rc=$? | $(grep -E 'OpenASH 一侧|VERDICT' dryrun_gm4_noresult.out | tr '\n' ' ')"
grep -q 'VERDICT: 未通过（无结果）' dryrun_gm4_noresult.out || { echo "   !! did not end in the no-result verdict"; ok=0; }
grep -qE 'Traceback' dryrun_gm4_noresult.out && { echo "   !! traceback"; ok=0; }
rmdir _gm4_empty_root
FAIR_CONTESTANT=gdnm4 wsl_venv/bin/python -u dryrun_verdict_fair.py > dryrun_gm4_fair_console.out 2>&1
echo "dryrun_verdict_fair.py: rc=$? | $(grep -E 'OpenASH 一侧|VERDICT' dryrun_verdict_fair.out | tr '\n' ' ')"
grep -qE 'Traceback' dryrun_verdict_fair.out && { echo "   !! traceback in dryrun_verdict_fair"; ok=0; }
grep -q 'VERDICT: ' dryrun_verdict_fair.out || { echo "   !! dryrun_verdict_fair printed no verdict"; ok=0; }
grep -q 'gdnm4' dryrun_verdict_fair.out || { echo "   !! dryrun_verdict_fair did not run with gdnm4"; ok=0; }
NONE=/mnt/f/OpenASH2605/_gm4_none.json
FAIR_ROOT=/mnt/f/OpenASH2605 FAIR_CONTESTANT=gdnm4 FAIR_RESULTS=$NONE FAIR_POS2048=$NONE wsl_venv/bin/python -u verdict_gm4_extra.py > dryrun_gm4_extra.out 2>&1
r=$?; echo "verdict_gm4_extra.py (no result): rc=$r | $(grep -E 'VERDICT' dryrun_gm4_extra.out)"
{ [ "$r" -eq 1 ] && grep -q 'VERDICT(GM-4): 未通过（无结果）' dryrun_gm4_extra.out; } || { echo "   !! unexpected"; ok=0; }
grep -qE 'Traceback' dryrun_gm4_extra.out && { echo "   !! traceback"; ok=0; }
wsl_venv/bin/python -u dryrun_verdict_gm4_extra.py > dryrun_gm4_extra_console.out 2>&1
r=$?; echo "dryrun_verdict_gm4_extra.py: rc=$r | $(grep -E '^(better|par|worse|fewwins|noresult|killed) |^DRYRUN' dryrun_verdict_gm4_extra.out | tr '\n' ';')"
{ [ "$r" -eq 0 ] && grep -q 'DRYRUN VERDICT GM4 EXTRA OK' dryrun_verdict_gm4_extra.out; } || { echo "   !! the dry run of verdict_gm4_extra.py did not pass"; ok=0; }

echo "######## 3. leftover GM-3 names (non-comment lines) and init_seed ########"
for f in chain_gm4.sh smoke_gm4.sh run_gm4_bench.sh gm4_supervise.sh gm4_driver.ps1; do
  echo "$f: $(grep -vE '^\s*#' "$f" | grep -cE 'gm3|gdnm3|GM3') lines mention GM-3 (allowed only in chain_gm4.sh's BENCH_KEYS)"
done
bad=$(grep -nvE '^\s*#' chain_gm4.sh | grep -E 'gm3|gdnm3|GM3' | grep -v 'BENCH_KEYS=')
[ -z "$bad" ] || { echo "$bad" | cut -c1-200; ok=0; }
for f in smoke_gm4.sh run_gm4_bench.sh gm4_supervise.sh gm4_driver.ps1; do
  [ "$(grep -vE '^\s*#' "$f" | grep -cE 'gm3|gdnm3|GM3')" -eq 0 ] || { echo "   !! $f mentions GM-3"; ok=0; }
done
grep -q 'init_seed' chain_gm4.sh && { echo "   !! chain_gm4.sh passes --init_seed (GM-4 uses the default seed 2024)"; ok=0; }
grep -nE 'train_arm gm4|FAIR_CONTESTANT|GM4_GO|verdict_gm4|bash smoke_gm4|BENCH_KEYS=' chain_gm4.sh | cut -c1-230

echo "######## 4. every bench key resolves to the right architecture (the loader's real rule) ########"
KEYS=$(grep -oE 'BENCH_KEYS="[^"]*"' chain_gm4.sh | head -1 | sed -E 's/BENCH_KEYS="//; s/"$//')
echo "keys: $KEYS"
KEYS="$KEYS" wsl_venv/bin/python - <<'EOF'
import os
import re
import sys

keys = os.environ['KEYS'].split(',')
b = open('bench_longrange.py', encoding='utf-8').read()
p = open('probe_pos2048.py', encoding='utf-8').read()
i0 = b.index('ARCH_MAP = [')
block = b[i0:b.index('arch = None', i0)]
am = re.findall(r"\('([A-Za-z0-9_]+)', '([A-Za-z0-9_]+)'\)", block)
pos = dict(re.findall(r"'([A-Za-z0-9_]+)': '([A-Za-z0-9_]+)'", p))
EXPECT = {'full_gdnm4_160k': 'gdnm4', 'full_gdnm3_160k': 'gdnm3', 'full_gdnm3_s2_160k': 'gdnm3',
          'full_gdn_bs32_160k': 'gdn', 'full_v53dmk_160k': 'v53dmk'}
bad = 0
for k in keys:
    hit = next(((pre, a) for pre, a in am if k.startswith(pre)), None)          # 第一个前缀命中者胜
    if hit:
        resolved = hit[1]
    elif k.startswith('full_gdn'):                                             # 其余 full_gdn* 走纯 GDN 基线的前缀分支
        resolved = 'gdn(prefix branch)'
    else:
        resolved = None
    want = EXPECT.get(k)
    good = (resolved == want or (want == 'gdn' and resolved == 'gdn(prefix branch)')) and pos.get(k) == want
    print('   %-22s -> bench: %-20s | pos2048: %-8s | expected %-8s | %s' % (k, resolved, pos.get(k), want, 'OK' if good else '!! WRONG'))
    bad += not good
e = "('full_gdnm4_160k', 'gdnm4')" in b
before = e and b.index("('full_gdnm4_160k', 'gdnm4')") < b.index("key.startswith('full_gdn')")
print('ARCH_MAP entries: %d | the full_gdnm4_160k entry is registered and sits before the full_gdn prefix branch: %s' % (len(am), before))
bad += not before
raise SystemExit(1 if bad else 0)
EOF
[ $? -eq 0 ] || { echo "   !! a bench key does not resolve as expected"; ok=0; }

echo "######## 5. 40k gate line ########"
LINE=$(grep -A1 -E "step +40000 \|" /mnt/e/OpenASH_loom/full_gdn_bs32_160k_wsl.log | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/' | awk '{printf "%.3f", $1 * 1.05}')
echo "gate line (same arithmetic as the chain): $LINE (pre-registered: 8.526)"
[ "$LINE" = "8.526" ] || { echo "   !! differs from the pre-registered line"; ok=0; }

if [ $CPU_ONLY -eq 0 ]; then
  echo "######## 6. default path bitwise: the original smoke_gm3.sh (gdnm3, default seed 2024) ########"
  bash smoke_gm3.sh
  grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' smoke_gm3.out | cut -c1-160
  for x in 'step     1 | loss 10.230' 'step   100 | loss 7.612' 'step   200 | loss 5.862' 'step   300 | loss 4.947' \
           'val 4.5145 | ppl 91.33' '@ 1024: 4.4706' '@ 2048: 4.4659' 'GM3 SMOKE PASS'; do
    if grep -qF "$x" smoke_gm3.out; then echo "   same as GM-3 launch: $x"; else echo "   DIFFERS from GM-3 launch: $x"; ok=0; fi
  done
  echo "######## 7. full-precision A/B on the training graph (gdnm3 vs gdnm4, 100 steps) ########"
  bash run_ab_gm4.sh
  echo "######## 8. smoke_gm4.sh (unit tests + 300 steps, default seed 2024) ########"
  bash smoke_gm4.sh
fi
echo "######## results of 6-8 (must be newer than the sources and PASS) ########"
for out in smoke_gm3.out ab_gm4.out smoke_gm4.out init_baseline.json; do
  for src in $SRCS; do
    [ "$src" -nt "$out" ] && { echo "   !! $src is newer than $out"; ok=0; }
  done
done
grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' smoke_gm4.out | cut -c1-160
grep -qF 'GM3 SMOKE PASS' smoke_gm3.out || { echo "   !! smoke_gm3.out does not say PASS"; ok=0; }
grep -E '初始权重|重复一步|第 1 步|第 100 步|GM4 A/B' ab_gm4.out
grep -q 'GM4 A/B PASS' ab_gm4.out || { echo "   !! the A/B did not pass"; ok=0; }
grep -q 'GM4 SMOKE PASS' smoke_gm4.out || { echo "   !! smoke_gm4 did not pass"; ok=0; }
grep -E '^\d\)|unit' smoke_gm4.out | cut -c1-200

echo "######## 1 (cont.). init hash result ########"
wait $CPU_PID
crc=$?
cat init_baseline_gm4.out
{ [ $crc -eq 0 ] && grep -q 'BASELINE OK' init_baseline_gm4.out; } || { echo "   !! the baseline was not updated cleanly"; ok=0; }
wsl_venv/bin/python -c "import json; d = json.load(open('init_baseline.json', encoding='utf-8')); print('baseline: %d archs | gdnm4 registered: %s | gdnm4 hash == gdnm3 hash: %s' % (len(d), 'gdnm4' in d, d.get('gdnm4', {}).get('sha256') == d.get('gdnm3', {}).get('sha256') and 'gdnm4' in d))"
echo "=== prelaunch_gm4 done $(date '+%F %T') rc=$([ $ok -eq 1 ] && echo 0 || echo 1) ==="
[ $ok -eq 1 ]
