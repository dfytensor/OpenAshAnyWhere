# -*- coding: utf-8 -*-
"""gen_gm.py — 一次性生成器（跑一次）：由 FAIR-1 的链脚本生成 GM-1（gm = 官方 GDN 主干 + MEM 头）的链脚本。
   每处替换都核对出现次数，对不上就中止、不写任何文件。FAIR-1 的脚本原样保留（已归档）。"""
import re
import sys

R = 'F:/OpenASH2605/'
out = {}
fail = []


def rep(s, old, new, n, tag):
    c = s.count(old)
    if c != n:
        fail.append('%s: expected %d, found %d for %r' % (tag, n, c, old[:70]))
        return s
    return s.replace(old, new)


# ---- chain ----
s = open(R + 'chain_fair.sh', encoding='utf-8').read()
cut = s.index('# ---- A. 官方 GDN')
body = s[s.index('cd /mnt/f/OpenASH2605'):cut]
header = ('#!/bin/bash\n'
          '# chain_gm.sh — GM-1：gm（官方 FLA GDN 的主干 + OpenASH 的 MEM 头旁路，baseline_gdn_mem.py，arch gdnm）\n'
          '#   对 GDN 公平配方那一臂（FAIR-1 的 A 臂，full_gdn_bs32_160k）的配对对局：协议逐项相同（bs32、span 种子 23、160k 步、\n'
          '#   同数据顺序、同学习率调度、每 8000 步在 384 / 1024 / 2048 三个长度上验证），只差「有没有 MEM 旁路」。\n'
          '#   → 官方四探针 bench → L=2048 逐位置探针 → 判读（verdict_fair.py 以 FAIR_CONTESTANT=gdnm 运行）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：GM-1」。发射条件：放行标记 E:\\OpenASH_loom\\GM_GO（预注册提交后才放）。\n'
          '#   阶段 0 在空闲 GPU 上跑冒烟（smoke_gm.sh 自己写 smoke_gm.out），失败则不发射。续训存档每 4000 步、崩溃自动续训（≤8 次）、\n'
          '#   两段式看门狗；40k 守门（只杀不捧）：第 40000 步的验证 ppl 超过 GDN 公平配方同步数的 +5% 即终止。\n'
          '#   由 gen_gm.py 从 chain_fair.sh 生成。\n')
t = re.sub(r'\bfair\b', 'gm', body)
t = rep(t, 'fair_status.txt', 'gm_status.txt', 1, 'chain')
t = rep(t, 'FAIR_GO', 'GM_GO', 1, 'chain')
t = rep(t, 'rm -f smoke_fair.out smoke_fair_gdn.out smoke_fair_v53dy.out', 'rm -f smoke_gm.out', 1, 'chain')
t = rep(t, 'run_stage SMOKE smoke_fair.run smoke_fair.out 1800 bash smoke_fair.sh || fail 0-smoke',
        'run_stage SMOKE smoke_gm.run smoke_gm.out 1800 bash smoke_gm.sh || fail 0-smoke', 1, 'chain')
t = rep(t, 'grep -q "FAIR SMOKE PASS" smoke_fair.out || fail 0-smoke-nopass', 'grep -q "GM SMOKE PASS" smoke_gm.out || fail 0-smoke-nopass', 1, 'chain')
tail = '''# ---- A. gm：与 GDN 公平配方完全相同的协议（bs32、种子 23、160k 步）；守门线 = GDN 公平配方第 40000 步 × 1.05 ----
LINE=$(grep -A1 -E "step +40000 \\|" "$ROOT/full_gdn_bs32_160k_wsl.log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\\1/' | awk '{printf "%.3f", $1 * 1.05}')
echo "gm 40k gate line: $LINE $(date '+%F %T')" >> "$ST"
[ -n "$LINE" ] || fail A-gateline
train_arm gm gdnm full_gdnm_160k "$LINE" 0; rc_a=$?
echo "gm result rc=$rc_a (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_a -eq 1 ] && fail A-gm

# ---- B. 官方四探针 bench（不开加速开关）+ L=2048 逐位置探针 + 判读 ----
if [ $rc_a -eq 0 ]; then
  export BENCH_KEYS="full_gdnm_160k,full_gdn_bs32_160k,full_v53dmk_160k,full_v53dy_80k"
  echo "gm bench BENCH_KEYS=$BENCH_KEYS" >> "$ST"
  run_stage BENCH probe_gm_bench.run probe_gm_bench.out 1800 bash run_gm_bench.sh || fail B-bench
  run_stage POS2048 probe_pos2048.run probe_pos2048.out 1800 wsl_venv/bin/python -u probe_pos2048.py || fail B-pos2048
  cp pos2048_results.json v35_release/results/pos2048_gm1.json && echo "gm pos2048 archived $(date '+%F %T')" >> "$ST"
fi
run_stage VERDICT verdict_gm.out verdict_gm.out 600 env FAIR_CONTESTANT=gdnm FAIR_RESULTS=v35_release/results/longrange_results_gm1.json FAIR_POS2048=v35_release/results/pos2048_gm1.json wsl_venv/bin/python -u verdict_fair.py || fail C-verdict
echo "gm chain DONE $(date '+%F %T')" >> "$ST"
'''
_stray = [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if 'fair' in ln.lower()]
assert not _stray, 'chain: stray fair outside comments: %r' % _stray
out['chain_gm.sh'] = header + t + tail

# ---- bench runner ----
s = open(R + 'run_fair_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_fair_bench.sh', 'run_gm_bench.sh', 1, 'bench')
t = rep(t, 'FAIR-1', 'GM-1', 1, 'bench')
t = rep(t, 'probe_fair_bench.out', 'probe_gm_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_fair1.json', 'longrange_results_gm1.json', 3, 'bench')
out['run_gm_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'fair_supervise.sh', encoding='utf-8').read()
t = rep(s, 'fair_supervise.sh', 'gm_supervise.sh', 1, 'sup')
t = rep(t, 'FAIR-1', 'GM-1', 1, 'sup')
t = rep(t, 'fair_status.txt', 'gm_status.txt', 1, 'sup')
t = rep(t, 'fair chain DONE|fair chain FAILED', 'gm chain DONE|gm chain FAILED', 1, 'sup')
t = rep(t, 'bash chain_fair.sh', 'bash chain_gm.sh', 3, 'sup')
t = rep(t, 'fair supervisor:', 'gm supervisor:', 3, 'sup')
out['gm_supervise.sh'] = t

# ---- driver ----
s = open(R + 'fair_driver.ps1', encoding='utf-8').read()
t = rep(s, 'fair_driver.ps1', 'gm_driver.ps1', 1, 'drv')
t = rep(t, 'FAIR-1 chain (fair-recipe match: the official FLA GDN vs the OpenASH side, both with\n#   train_ab at batch 32, the same data order and 160k steps;',
        'GM-1 chain (gm = the official FLA GDN backbone plus the OpenASH MEM-head bypass, with the same\n#   protocol as the fair-recipe GDN arm: batch 32, the same data order, 160k steps;', 1, 'drv')
t = rep(t, 'fair_supervise.sh', 'gm_supervise.sh', 1, 'drv')
t = rep(t, 'fair chain DONE|fair chain FAILED', 'gm chain DONE|gm chain FAILED', 1, 'drv')
t = rep(t, 'fair_status.txt', 'gm_status.txt', 1, 'drv')
t = rep(t, 'verdict_fair.out', 'verdict_gm.out', 1, 'drv')
t = rep(t, '=== fair status (tail) ===', '=== gm status (tail) ===', 1, 'drv')
t = rep(t, 'The chain needs about 11.5 hours (two 160k runs at about 124 ms per step + smoke and bench); 390 ticks x 2 min = 13 h.',
        'The chain needs about 6.5 hours (one 160k run at about 139 ms per step + smoke and bench); 270 ticks x 2 min = 9 h.', 1, 'drv')
t = rep(t, 'param([int]$MaxTicks = 390, [int]$SleepSec = 120)', 'param([int]$MaxTicks = 270, [int]$SleepSec = 120)', 1, 'drv')
out['gm_driver.ps1'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
