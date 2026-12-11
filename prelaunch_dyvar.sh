#!/bin/bash
# prelaunch_dyvar.sh <name> <arch> [--cpu-only] — dy 系新变体（80k 步，与 dy@80k 同配方同数据顺序、默认种子 2024）的发射前检查（通用）。
#   ①（CPU）初始化哈希回归：全部变体 0 变化（新变体须已由 update_init_baseline_dyvar.sh 收进基线）；打印它的哈希是否等于 v53dy 的
#   ②（CPU）判读干跑：verdict_dyvar.py 以 DYV_KEY=full_<arch>_80k 指向空目录 → 「未通过（无结果）」，无 Traceback
#   ③（CPU）生成出的脚本里不得残留 dyi 的名字（非注释行），也不得有 --init_seed 2025
#   ④（CPU）bench 的每一个键都解析到正确的架构（加载器的真实规则：ARCH_MAP 第一个前缀命中者胜，其次才是 full_gdn 前缀分支；
#      两张映射表都要登记——dyR 的链就是在逐位置探针那张表上失败的）
#   ⑤（CPU）40k 守门线 = 9.944（与链里同一套算法）
#   ⑥（GPU，约 4 分钟）run_idshare_tests.sh：默认路径与六开关路径下 dy@80k 的逐位回归（A、B 两节）
#   ⑦（GPU，约 1 分钟）run_ab_dyvar.sh <arch>：v53dy 对变体的全精度 A/B（改动在训练图里起作用）
#   ⑧（GPU，约 2 分钟）smoke_<name>.sh 通过
#   --cpu-only：不重跑 ⑥⑦⑧（它们必须已在这份源码上跑过：输出比源码新且 PASS）。
#   记录文件与真实退出码由调用方重定向写入（不要经 `wsl -e bash -c` 传含 $? 的命令）。
cd /mnt/f/OpenASH2605
NAME="$1"; ARCH="$2"; CPU_ONLY=0; [ "$3" == "--cpu-only" ] && CPU_ONLY=1
[ -n "$NAME" ] && [ -n "$ARCH" ] || { echo "usage: prelaunch_dyvar.sh <name> <arch> [--cpu-only]"; exit 2; }
UP=$(echo "$NAME" | tr a-z A-Z)
KEY="full_${ARCH}_80k"
echo "=== prelaunch_dyvar ($NAME = $ARCH) start $(date '+%F %T') ==="
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_|[s]moke_" > /dev/null; then echo "REFUSING: a training/smoke process is alive"; exit 3; fi
ok=1
SRCS="open_ash_v3.py train_ab.py fla_pack.py bench_longrange.py probe_pos2048.py"

echo "######## 1. init hash ########"
wsl_venv/bin/python -c "import json; d = json.load(open('init_baseline.json', encoding='utf-8')); a, b = d.get('$ARCH', {}), d.get('v53dy', {}); print('baseline: %d archs | $ARCH registered: %s | hash == v53dy hash: %s (params %s / %s)' % (len(d), '$ARCH' in d, bool(a.get('sha256')) and a.get('sha256') == b.get('sha256'), a.get('params'), b.get('params')))"
grep -q "\"$ARCH\"" init_baseline.json || { echo "   !! $ARCH is not registered in init_baseline.json (run update_init_baseline_dyvar.sh $ARCH)"; ok=0; }

echo "######## 2. verdict dry run ########"
mkdir -p _dyvar_empty_root
DYV_ROOT=/mnt/f/OpenASH2605/_dyvar_empty_root DYV_KEY="$KEY" wsl_venv/bin/python -u verdict_dyvar.py > "dryrun_verdict_$NAME.out" 2>&1
echo "verdict_dyvar.py (no result): rc=$? | $(grep -E 'VERDICT' "dryrun_verdict_$NAME.out")"
grep -q 'VERDICT: 未通过（无结果）' "dryrun_verdict_$NAME.out" || { echo "   !! did not end in the no-result verdict"; ok=0; }
grep -qE 'Traceback' "dryrun_verdict_$NAME.out" && { echo "   !! traceback"; ok=0; }
rmdir _dyvar_empty_root

echo "######## 3. leftover dyi names (non-comment lines) and init_seed 2025 ########"
for f in "chain_$NAME.sh" "run_${NAME}_bench.sh" "${NAME}_supervise.sh" "${NAME}_driver.ps1"; do
  n=$(grep -vE '^\s*#' "$f" | grep -cE 'dyi|DYI')
  echo "$f: $n leftover lines"
  [ "$n" -eq 0 ] || ok=0
done
n=$(grep -vE '^\s*#' "smoke_$NAME.sh" | grep -cE 'dyi|DYI')
echo "smoke_$NAME.sh: $n leftover lines"
[ "$n" -eq 0 ] || ok=0
grep -q 'init_seed 2025' "chain_$NAME.sh" && { echo "   !! chain passes --init_seed 2025"; ok=0; }
grep -nE "train_arm $NAME |DYV_KEY=|${UP}_GO|verdict_dyvar|bash smoke_$NAME|BENCH_KEYS=" "chain_$NAME.sh" | cut -c1-230

echo "######## 4. every bench key resolves to the right architecture ########"
KEYS=$(grep -oE 'BENCH_KEYS="[^"]*"' "chain_$NAME.sh" | head -1 | sed -E 's/BENCH_KEYS="//; s/"$//')
echo "keys: $KEYS"
KEYS="$KEYS" ARCH="$ARCH" wsl_venv/bin/python - <<'EOF'
import os
import re
import sys

keys = os.environ['KEYS'].split(',')
ARCH = os.environ['ARCH']
b = open('bench_longrange.py', encoding='utf-8').read()
p = open('probe_pos2048.py', encoding='utf-8').read()
i0 = b.index('ARCH_MAP = [')
am = re.findall(r"\('([A-Za-z0-9_]+)', '([A-Za-z0-9_]+)'\)", b[i0:b.index('arch = None', i0)])
pos = dict(re.findall(r"'([A-Za-z0-9_]+)': '([A-Za-z0-9_]+)'", p))
EXPECT = {'full_' + ARCH + '_80k': ARCH, 'full_v53dy_80k': 'v53dy', 'full_v53dy_s2_80k': 'v53dy', 'full_gdn_bs32_160k': 'gdn'}
bad = 0
for k in keys:
    hit = next(((pre, a) for pre, a in am if k.startswith(pre)), None)          # 第一个前缀命中者胜
    resolved = hit[1] if hit else ('gdn(prefix branch)' if k.startswith('full_gdn') else None)
    want = EXPECT.get(k)
    good = (resolved == want or (want == 'gdn' and resolved == 'gdn(prefix branch)')) and pos.get(k) == want
    print('   %-22s -> bench: %-20s | pos2048: %-8s | expected %-8s | %s' % (k, resolved, pos.get(k), want, 'OK' if good else '!! WRONG'))
    bad += not good
raise SystemExit(1 if bad else 0)
EOF
[ $? -eq 0 ] || { echo "   !! a bench key does not resolve as expected"; ok=0; }

echo "######## 5. 40k gate line ########"
LINE=$(grep -A1 -E "step +40000 \|" /mnt/e/OpenASH_loom/full_v53dmn_80k_wsl.log | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/' | awk '{printf "%.3f", $1 * 1.10}')
echo "gate line (same arithmetic as the chain): $LINE (pre-registered: 9.944)"
[ "$LINE" = "9.944" ] || { echo "   !! differs from the pre-registered line"; ok=0; }

if [ $CPU_ONLY -eq 0 ]; then
  echo "######## 6. run_idshare_tests.sh (default path bitwise: HEAD vs working tree, dy@80k, both numerical paths) ########"
  bash run_idshare_tests.sh
  echo "######## 7. run_ab_dyvar.sh $ARCH ########"
  bash "run_ab_dyvar.sh" "$ARCH"
  echo "######## 8. smoke_$NAME.sh ########"
  bash "smoke_$NAME.sh"
fi
echo "######## results of 6-8 (must be newer than the sources and PASS) ########"
for out in regress_idshare_default.out regress_idshare_tf3.out "ab_$ARCH.out" "smoke_$NAME.out"; do
  for src in $SRCS; do
    [ "$src" -nt "$out" ] && { echo "   !! $src is newer than $out"; ok=0; }
  done
done
grep -H 'IDSHARE REGRESSION' regress_idshare_default.out regress_idshare_tf3.out | cut -c1-160
grep -q 'IDSHARE REGRESSION: PASS' regress_idshare_default.out && grep -q 'IDSHARE REGRESSION: PASS' regress_idshare_tf3.out || { echo "   !! a regression did not pass"; ok=0; }
grep -q "DYVAR A/B PASS" "ab_$ARCH.out" || { echo "   !! the A/B did not pass"; ok=0; }
grep -E '初始权重|重复一步|第 1 步|第 100 步|DYVAR A/B' "ab_$ARCH.out"
grep -E 'unit|step +(1|100|200|300) \||>> val|SMOKE' "smoke_$NAME.out" | cut -c1-160
grep -q "${UP} SMOKE PASS" "smoke_$NAME.out" || { echo "   !! smoke did not pass"; ok=0; }
echo "=== prelaunch_dyvar ($NAME) done $(date '+%F %T') rc=$([ $ok -eq 1 ] && echo 0 || echo 1) ==="
[ $ok -eq 1 ]
