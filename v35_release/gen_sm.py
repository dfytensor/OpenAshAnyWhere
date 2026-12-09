# -*- coding: utf-8 -*-
"""gen_sm.py — 一次性生成器（跑一次）：由 LEAN-2 的链脚本生成 SM-1（侧记忆升级：dz，对照臂 zc 按条件才跑）的链脚本。
   前缀（守护函数、阶段启动器、40k 守门、train_arm）从 chain_lean2.sh 原样继承（训练命令相同：80k 步、TF3 配置），
   只换名字与冒烟那两行；臂与后续阶段是新写的尾部。每处替换都核对出现次数，对不上就中止、不写任何文件；
   生成前自查非注释行里不得残留 LEAN-2 的名字。"""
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
s = open(R + 'chain_lean2.sh', encoding='utf-8').read()
cut = s.index('# ---- A. dy')
body = s[s.index('cd /mnt/f/OpenASH2605'):cut]
header = ('#!/bin/bash\n'
          '# chain_sm.sh — SM-1：侧记忆升级。A 臂 dz（v53dz = dy + 侧记忆 6 头 × 256，MoE 专家隐层缩到 1088，105,495,067）\n'
          '#   对 dy@80k（LEAN-2 训好的那一档）的配对筛选：80k 步 = 2 epochs，同配方、同数据顺序、同数值路径（TF3 配置的六个开关）。\n'
          '#   B 臂 zc（v53zc = dy 只把专家隐层缩到 1088）是对照，把 FFN 缩小的代价从内存的效应里分离出来；按预注册，\n'
          '#   只在 dz 没有比 dy 好 ≥ 2% 时才跑（sm_stage1.py）。之后官方四探针 bench → L=2048 逐位置探针 → 判读（verdict_sm.py）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：SM-1」。发射条件：放行标记 E:\\OpenASH_loom\\SM_GO（预注册提交后才放）。\n'
          '#   阶段 0 在空闲 GPU 上跑冒烟（smoke_sm.sh 自己写 smoke_sm.out），失败则不发射。续训存档每 4000 步、崩溃自动续训（≤8 次）、\n'
          '#   两段式看门狗；两条臂都有 40k 守门（只杀不捧）：第 40000 步的验证 ppl 超过 dy@80k 同步数的 +5% 即终止。\n'
          '#   由 gen_sm.py 从 chain_lean2.sh 生成。\n')
t = rep(body, 'lean2_status.txt', 'sm_status.txt', 1, 'chain')
t = rep(t, 'LEAN2_GO', 'SM_GO', 1, 'chain')
t = re.sub(r'\blean2\b', 'sm', t)
t = rep(t, 'BENCH_KEYS="full_v53dy_80k,full_v53dx_80k,full_v53dmn_80k,full_gdn_160k"\n', '', 1, 'chain')
t = rep(t, 'rm -f smoke_lean2.out', 'rm -f smoke_sm.out', 1, 'chain')
t, n_sub = re.subn(r'run_stage SMOKE smoke_lean2\.out smoke_lean2\.out 1800 env LEAN_ARCH=[^\n]*\n',
                   'run_stage SMOKE smoke_sm.run smoke_sm.out 1800 bash smoke_sm.sh || fail 0-smoke\n', t)
if n_sub != 1:
    fail.append('chain: SMOKE stage line: expected 1, found %d' % n_sub)
t = rep(t, 'grep -q "LEAN SMOKE PASS" smoke_lean2.out || fail 0-smoke-nopass', 'grep -q "SM SMOKE PASS" smoke_sm.out || fail 0-smoke-nopass', 1, 'chain')
_stray = [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if 'lean' in ln.lower()]
assert not _stray, 'chain: stray LEAN names outside comments: %r' % _stray
tail = r'''# ---- A. 侧记忆升级臂 dz：对照 dy@80k（同配方、同数值路径、同数据顺序）；守门线 = dy@80k 第 40000 步的验证 ppl × 1.05 ----
LINE=$(grep -A1 -E "step +40000 \|" "$ROOT/full_v53dy_80k_wsl.log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/' | awk '{printf "%.3f", $1 * 1.05}')
echo "sm 40k gate line: $LINE $(date '+%F %T')" >> "$ST"
[ -n "$LINE" ] || fail A-gateline
train_arm dz v53dz full_v53dz_80k "$LINE" 3e-6; rc_a=$?
echo "sm dz result rc=$rc_a (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_a -eq 1 ] && fail A-dz
# A 臂的最终权重与日志已落盘并校验（train_ab 退出 0 之后才会走到这里）：删掉它的续训存档，给对照臂腾地方
[ -f "$ROOT/full_v53dz_80k/model.pt" ] && rm -f "$ROOT/full_v53dz_80k/resume_latest.pt"

# ---- B. 对照臂 zc（只缩 FFN）：按预注册，只在 dz 没有比 dy 好到 2% 时才跑 ----
KEYS="full_v53dz_80k"
if [ $rc_a -eq 0 ]; then
  R1=$(wsl_venv/bin/python sm_stage1.py 2>> "$ST" | tail -1)
  echo "sm stage 1: dz 对 dy@80k，最后四个验证点 ppl 比值的几何均值 = $R1%（≤ −2.00 则按预注册跳过对照臂）$(date '+%F %T')" >> "$ST"
  if awk -v r="$R1" 'BEGIN { exit !(r > -2.0) }'; then
    train_arm zc v53zc full_v53zc_80k "$LINE" 3e-6; rc_b=$?
    echo "sm zc result rc=$rc_b (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
    [ $rc_b -eq 1 ] && fail B-zc
    [ -f "$ROOT/full_v53zc_80k/model.pt" ] && KEYS="$KEYS,full_v53zc_80k"
  else
    echo "sm: control arm skipped by pre-registration $(date '+%F %T')" >> "$ST"
  fi
  export BENCH_KEYS="$KEYS,full_v53dy_80k,full_gdn_bs32_160k,full_v53dmk_160k"
  echo "sm bench BENCH_KEYS=$BENCH_KEYS" >> "$ST"
  run_stage BENCH probe_sm_bench.run probe_sm_bench.out 1800 bash run_sm_bench.sh || fail C-bench
  run_stage POS2048 probe_pos2048.run probe_pos2048.out 1800 wsl_venv/bin/python -u probe_pos2048.py || fail C-pos2048
  cp pos2048_results.json v35_release/results/pos2048_sm1.json && echo "sm pos2048 archived $(date '+%F %T')" >> "$ST"
fi
run_stage VERDICT verdict_sm.out verdict_sm.out 600 wsl_venv/bin/python -u verdict_sm.py || fail D-verdict
echo "sm chain DONE $(date '+%F %T')" >> "$ST"
'''
out['chain_sm.sh'] = header + t + tail

# ---- supervisor ----
s = open(R + 'lean2_supervise.sh', encoding='utf-8').read()
t = rep(s, 'lean2_supervise.sh', 'sm_supervise.sh', 1, 'sup')
t = rep(t, 'LEAN-2', 'SM-1', 1, 'sup')
t = rep(t, 'lean2_status.txt', 'sm_status.txt', 1, 'sup')
t = rep(t, 'lean2 chain DONE|lean2 chain FAILED', 'sm chain DONE|sm chain FAILED', 1, 'sup')
t = rep(t, 'bash chain_lean2.sh', 'bash chain_sm.sh', 3, 'sup')
t = rep(t, 'lean2 supervisor:', 'sm supervisor:', 3, 'sup')
out['sm_supervise.sh'] = t

# ---- driver ----
s = open(R + 'lean2_driver.ps1', encoding='utf-8').read()
t = rep(s, 'lean2_driver.ps1', 'sm_driver.ps1', 1, 'drv')
t = rep(t, 'LEAN-2 chain (dy = dx with a full-rank input embedding, at 80k steps vs the existing dmn@80k and dx@80k;',
        'SM-1 chain (dz = dy with a GDN-scale side memory, at 80k steps vs the existing dy@80k, with a shrink-FFN-only\n#   control arm that runs only if dz does not beat dy by 2%;', 1, 'drv')
t = rep(t, 'lean2_supervise.sh', 'sm_supervise.sh', 1, 'drv')
t = rep(t, 'lean2 chain DONE|lean2 chain FAILED', 'sm chain DONE|sm chain FAILED', 1, 'drv')
t = rep(t, 'lean2_status.txt', 'sm_status.txt', 1, 'drv')
t = rep(t, 'verdict_lean2.out', 'verdict_sm.out', 1, 'drv')
t = rep(t, '=== lean2 status (tail) ===', '=== sm status (tail) ===', 1, 'drv')
t = rep(t, 'The chain needs about 5 hours (one 80k run at about 160-190 ms per step + bench); 330 ticks x 2 min = 11 h.',
        'The chain needs up to about 7 hours (dz at about 165 ms per step for 80k steps, plus the control arm at about 126 ms, plus bench); 270 ticks x 2 min = 9 h.', 1, 'drv')
t = rep(t, 'param([int]$MaxTicks = 330, [int]$SleepSec = 120)', 'param([int]$MaxTicks = 270, [int]$SleepSec = 120)', 1, 'drv')
out['sm_driver.ps1'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
