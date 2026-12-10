# -*- coding: utf-8 -*-
"""gen_gm3s.py — 一次性生成器（跑一次）：由 GM-3 的链脚本生成 GM-3R（GM-3 的复现种子：同一 arch gdnm3，初始化种子 2025，
   数据顺序不变）的链脚本。每处替换都核对出现次数，对不上就中止、不写任何文件；生成后自查非注释行里不得残留 GM-3 的名字
   （arch 名 gdnm3 与 bench 参照键 full_gdnm3_160k 是有意保留的）。gm3s_driver.ps1 是手写的。"""
import re
import sys

R = 'F:/OpenASH2605/'
out = {}
fail = []


def rep(s, old, new, n, tag):
    c = len(re.findall(old, s))
    if c != n:
        fail.append('%s: expected %d, found %d for %r' % (tag, n, c, old[:70]))
        return s
    return re.sub(old, new, s)


def stray(t):
    pat = r'(?<![A-Za-z0-9_])gm3(?![A-Za-z0-9_])|smoke_gm3(?!s)|probe_gm3(?!s)|verdict_gm3(?!s)|GM3_GO|chain_gm3\.sh|gm3_status'
    return [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if re.search(pat, ln)]


# ---- chain ----
s = open(R + 'chain_gm3.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_gm3s.sh — GM-3R：GM-3 的复现种子。gm3s = 与 GM-3 逐项相同的模型（arch gdnm3 = 官方 FLA GDN 的主干 + OpenASH 的 MEM 头旁路，\n'
          '#   读出归一化、键里身份段占一半能量），只把模型初始化的随机种子从 2024 换成 2025（--init_seed）；数据顺序（span 种子 23）不变。\n'
          '#   要回答的是：GM-3 的三条判据结果（LM −2.08%、召回 +0.146、长长度 +0.15%）在一条独立的 run 上还成不成立。\n'
          '#   协议与 GM-3 / GDN 公平配方那一臂逐项相同（bs32、160k 步、同数据顺序、同学习率调度、每 8000 步在 384 / 1024 / 2048 上验证）。\n'
          '#   → 官方四探针 bench（gm3@160k、gm2@160k 作参照）→ L=2048 逐位置探针 → 判读（verdict_fair.py 以 FAIR_CONTESTANT=gdnm3_s2 运行）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：GM-3R」。发射条件：放行标记 E:\\OpenASH_loom\\GM3S_GO（预注册提交后才放）。\n'
          '#   阶段 0 在空闲 GPU 上跑冒烟（smoke_gm3s.sh 自己写 smoke_gm3s.out），失败则不发射。40k 守门线同 GM-3（8.526）。由 gen_gm3s.py 从 chain_gm3.sh 生成。\n')
t = rep(body, r'\bgm3\b', 'gm3s', 30, 'chain')
t = rep(t, 'gm3_status.txt', 'gm3s_status.txt', 1, 'chain')
t = rep(t, 'GM3_GO', 'GM3S_GO', 1, 'chain')
t = rep(t, 'full_gdnm3_160k', 'full_gdnm3_s2_160k', 2, 'chain')
t = rep(t, 'export BENCH_KEYS="full_gdnm3_s2_160k,full_gdn_bs32_160k,full_gdnm2_160k,',
        'export BENCH_KEYS="full_gdnm3_s2_160k,full_gdn_bs32_160k,full_gdnm3_160k,full_gdnm2_160k,', 1, 'chain')
t = rep(t, r'train_ab\.py --arch "\$arch" --steps 160000', r'train_ab.py --arch "$arch" --init_seed 2025 --steps 160000', 1, 'chain')
t = rep(t, 'FAIR_CONTESTANT=gdnm3 ', 'FAIR_CONTESTANT=gdnm3_s2 ', 1, 'chain')
t = rep(t, 'longrange_results_gm3.json', 'longrange_results_gm3s.json', 1, 'chain')
t = rep(t, 'pos2048_gm3.json', 'pos2048_gm3s.json', 2, 'chain')
t = rep(t, 'verdict_gm3.out', 'verdict_gm3s.out', 2, 'chain')
t = rep(t, 'smoke_gm3.out', 'smoke_gm3s.out', 3, 'chain')
t = rep(t, 'smoke_gm3.run', 'smoke_gm3s.run', 1, 'chain')
t = rep(t, 'smoke_gm3.sh', 'smoke_gm3s.sh', 1, 'chain')
t = rep(t, 'GM3 SMOKE PASS', 'GM3S SMOKE PASS', 1, 'chain')
t = rep(t, 'probe_gm3_bench', 'probe_gm3s_bench', 2, 'chain')
t = rep(t, 'run_gm3_bench.sh', 'run_gm3s_bench.sh', 1, 'chain')
assert not fail, 'chain: count mismatches: %r' % fail
_st = stray(t)
assert not _st, 'chain: stray GM-3 names outside comments: %r' % _st
assert '--init_seed 2025' in t and 'FAIR_CONTESTANT=gdnm3_s2 ' in t
out['chain_gm3s.sh'] = header + t

# ---- smoke ----
s = open(R + 'smoke_gm3.sh', encoding='utf-8').read()
t = ('#!/bin/bash\n'
     '# smoke_gm3s.sh — GM-3R（GM-3 的复现种子）的冒烟：单元测试（与 GM-3 同一个 gdnm3）+ 300 步训练（--init_seed 2025；含三个长度的验证与续训存档）。\n'
     '#   本脚本的全部输出（含结论）写 smoke_gm3s.out——chain_gm3s.sh 盯着并在最后检查的就是这个文件。GPU 空闲时约 3 分钟。\n'
     + s[s.index('cd /mnt/f/OpenASH2605'):])
t = rep(t, 'smoke_gm3.out', 'smoke_gm3s.out', 1, 'smoke')
t = rep(t, 'smoke_gm3_train.out', 'smoke_gm3s_train.out', 6, 'smoke')
t = rep(t, '_smoke_gm3', '_smoke_gm3s', 1, 'smoke')
t = rep(t, 'train_ab.py --arch gdnm3 --steps 160000', 'train_ab.py --arch gdnm3 --init_seed 2025 --steps 160000', 1, 'smoke')
t = rep(t, 'GM3 SMOKE PASS', 'GM3S SMOKE PASS', 1, 'smoke')
t = rep(t, 'GM3 SMOKE FAIL', 'GM3S SMOKE FAIL', 1, 'smoke')
assert not fail, 'smoke: count mismatches: %r' % fail
assert not stray(t), 'smoke: stray GM-3 names outside comments: %r' % stray(t)
out['smoke_gm3s.sh'] = t

# ---- bench runner ----
s = open(R + 'run_gm3_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_gm3_bench.sh', 'run_gm3s_bench.sh', 1, 'bench')
t = rep(t, 'GM-3', 'GM-3R', 1, 'bench')
t = rep(t, 'probe_gm3_bench.out', 'probe_gm3s_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_gm3.json', 'longrange_results_gm3s.json', 3, 'bench')
assert not fail, 'bench: count mismatches: %r' % fail
assert not stray(t), 'bench: stray GM-3 names: %r' % stray(t)
out['run_gm3s_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'gm3_supervise.sh', encoding='utf-8').read()
t = rep(s, 'gm3_supervise.sh', 'gm3s_supervise.sh', 1, 'sup')
t = rep(t, 'GM-3', 'GM-3R', 1, 'sup')
t = rep(t, 'gm3_status.txt', 'gm3s_status.txt', 1, 'sup')
t = rep(t, 'chain_gm3.sh', 'chain_gm3s.sh', 3, 'sup')
t = rep(t, 'gm3 chain DONE|gm3 chain FAILED', 'gm3s chain DONE|gm3s chain FAILED', 2, 'sup')
t = rep(t, 'gm3 supervisor:', 'gm3s supervisor:', 3, 'sup')
assert not fail, 'sup: count mismatches: %r' % fail
assert not stray(t), 'sup: stray GM-3 names: %r' % stray(t)
out['gm3s_supervise.sh'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
