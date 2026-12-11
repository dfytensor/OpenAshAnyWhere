# -*- coding: utf-8 -*-
"""gen_dys.py — 一次性生成器（跑一次）：由 LEAN-2 的链脚本生成 dyR（dy 的复现种子：同一 arch v53dy、同一数值路径、同一数据顺序，
    初始化种子 2024 → 2025，80k 步）的链脚本、bench 脚本、监督脚本与 Windows 侧驱动。每处替换都核对出现次数，对不上就中止、
    不写任何文件；生成后自查非注释行里不得残留 LEAN-2 的名字。smoke_dys.sh、verdict_dys.py、prelaunch_dys.sh 是手写的。"""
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


def stray(t):
    pat = r'(?<![A-Za-z0-9_])lean2?(?![A-Za-z0-9_])|smoke_lean|probe_lean|verdict_lean|chain_lean|LEAN2_GO|lean_status'
    return [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if re.search(pat, ln)]


# ---- chain ----
s = open(R + 'chain_lean2.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_dys.sh — dyR：dy 的复现种子。dys = 与 dy@80k 逐项相同的模型、数值路径与协议（arch v53dy：5 层、键宽 256、MEM 3 + WRITE 5、\n'
          '#   侧记忆 4×96、满秩词嵌入、无位置嵌入、无 ① 衰减最大值通道；六个加速开关 + 融合 AdamW；bs32 × 80k 步 = 2 epochs），\n'
          '#   只把模型初始化的随机种子从 2024 换成 2025（--init_seed）；数据顺序（span 种子 23）不变。\n'
          '#   要回答的是：dy 对 GDN 公平配方的召回领先（官方 bench 末点五个 gap 的均值 +0.285，5/5）在一条独立的 run 上还成不成立。\n'
          '#   → 官方四探针 bench（dy@80k、GDN 公平配方 full_gdn_bs32_160k、dmn@80k 作参照）→ L=2048 逐位置探针 → 判读（verdict_dys.py）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：dyR」。发射条件：放行标记 E:\\OpenASH_loom\\DYS_GO（预注册提交后才放）。\n'
          '#   阶段 0 在空闲 GPU 上跑冒烟（smoke_dys.sh 自己写 smoke_dys.out），失败则不发射。40k 守门线与 dy 相同（dmn@80k 第 40000 步 × 1.10）。\n'
          '#   由 gen_dys.py 从 chain_lean2.sh 生成。\n')
t = rep(body, 'lean2', 'dys', 38, 'chain')
t = rep(t, 'LEAN2_GO', 'DYS_GO', 1, 'chain-go')
t = rep(t, 'run_stage SMOKE smoke_dys.out smoke_dys.out 1800 env LEAN_ARCH=v53dy LEAN_EXPECTED_PARAMS=105494237 LEAN_EXPECTED_EM=full '
            'wsl_venv/bin/python -u smoke_lean.py fused',
        'run_stage SMOKE smoke_dys.out smoke_dys.out 1800 bash smoke_dys.sh', 1, 'chain-smoke')
t = rep(t, 'grep -q "LEAN SMOKE PASS" smoke_dys.out', 'grep -q "DYS SMOKE PASS" smoke_dys.out', 1, 'chain-smoke-pass')
t = rep(t, 'BENCH_KEYS="full_v53dy_80k,full_v53dx_80k,full_v53dmn_80k,full_gdn_160k"',
        'BENCH_KEYS="full_v53dy_s2_80k,full_v53dy_80k,full_gdn_bs32_160k,full_v53dmn_80k"', 1, 'chain-keys')
t = rep(t, 'train_arm dy v53dy full_v53dy_80k "$LINE"', 'train_arm dys v53dy full_v53dy_s2_80k "$LINE"', 1, 'chain-arm')
t = rep(t, 'echo "dys dy result rc=', 'echo "dys result rc=', 1, 'chain-result')
t = rep(t, 'fail A-dy', 'fail A-dys', 1, 'chain-fail')
t = rep(t, 'pos2048_lean_dy.json', 'pos2048_dys.json', 1, 'chain-pos')
t = rep(t, 'wsl_venv/bin/python -u train_ab.py --arch "$arch" --steps 80000',
        'wsl_venv/bin/python -u train_ab.py --arch "$arch" --init_seed 2025 --steps 80000', 1, 'chain-seed')
t = rep(t, '# ---- A. dy（dx + 满秩词嵌入）：从头训练 80k 步（守门线 = dmn@80k 第 40000 步的验证 ppl × 1.10）----',
        '# ---- A. dyR（dy 的复现种子，--init_seed 2025）：从头训练 80k 步（守门线 = dmn@80k 第 40000 步的验证 ppl × 1.10）----', 1, 'chain-head')
t = rep(t, '40k gate line for dy:', '40k gate line for dys:', 1, 'chain-gate')
assert not fail, 'chain: count mismatches: %r' % fail
_st = stray(t)
assert not _st, 'chain: stray LEAN names outside comments: %r' % _st
assert '--init_seed 2025' in t and 'DYS_GO' in t and 'verdict_dys.py' in t and 'bash smoke_dys.sh' in t
out['chain_dys.sh'] = header + t

# ---- bench runner ----
s = open(R + 'run_lean2_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_lean2_bench.sh', 'run_dys_bench.sh', 1, 'bench')
t = rep(t, 'LEAN-2', 'dyR', 1, 'bench')
t = rep(t, 'probe_lean2_bench.out', 'probe_dys_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_lean_dy.json', 'longrange_results_dys.json', 3, 'bench')
assert not fail, 'bench: count mismatches: %r' % fail
assert not stray(t), 'bench: stray LEAN names: %r' % stray(t)
out['run_dys_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'lean2_supervise.sh', encoding='utf-8').read()
t = rep(s, 'lean2', 'dys', 10, 'sup')
t = rep(t, 'LEAN-2', 'dyR', 1, 'sup')
assert not fail, 'sup: count mismatches: %r' % fail
assert not stray(t), 'sup: stray LEAN names: %r' % stray(t)
out['dys_supervise.sh'] = t

# ---- driver ----
s = open(R + 'lean2_driver.ps1', encoding='utf-8').read()
t = rep(s, 'lean2', 'dys', 7, 'drv')
t = rep(t, 'LEAN-2', 'dyR', 1, 'drv')
t = rep(t, 'dy = dx with a full-rank input embedding, at 80k steps vs the existing dmn@80k and dx@80k;',
        'dy = the same model and protocol as dy@80k, initialisation seed 2025 instead of 2024, same data order; 80k steps;', 1, 'drv-desc')
t = rep(t, 'relaunches chain_lean.sh when', 'relaunches chain_dys.sh when', 1, 'drv-relaunch')
t = rep(t, '#   The chain needs about 5 hours (one 80k run at about 160-190 ms per step + bench); 330 ticks x 2 min = 11 h.',
        '#   The chain needs about 4.5 hours (one 80k run at about 125-160 ms per step + smoke and bench); 240 ticks x 2 min = 8 h.', 1, 'drv-hours')
t = rep(t, 'param([int]$MaxTicks = 330, [int]$SleepSec = 120)', 'param([int]$MaxTicks = 240, [int]$SleepSec = 120)', 1, 'drv-ticks')
assert not fail, 'drv: count mismatches: %r' % fail
assert not stray(t), 'drv: stray LEAN names: %r' % stray(t)
out['dys_driver.ps1'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
