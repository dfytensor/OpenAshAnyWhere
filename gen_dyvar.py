# -*- coding: utf-8 -*-
"""gen_dyvar.py — 通用生成器：由 dyi 的链脚本生成一个新的 dy 系变体（80k 步、与 dy@80k 同配方同数据顺序、默认种子 2024）的链脚本、冒烟、
    bench 脚本、监督脚本与 Windows 侧驱动。
    用法：python gen_dyvar.py --name dy4 --arch v53dy4 --desc "dy + MEM 头数 3 → 4" [--params 105494237] [--check | --measure]
    name 用在文件名与状态文件上（chain_<name>.sh、<name>_status.txt、放行标记 <NAME>_GO）；arch 是 train_ab.build 的键；
    checkpoint 键固定为 full_<arch>_80k。判读统一用 verdict_dyvar.py（判据模板与 dyi 的预注册相同；每个变体的预注册必须写明）。
    每处替换都核对出现次数（EXPECT 里的数是用 --measure 量出来后写死的），对不上就中止、不写任何文件；
    生成后自查非注释行里不得残留 dyi 的名字。替换次序：先是标题与判读那两处精确替换，再把 v53dyi → arch，最后把其余 dyi → name、DYI → NAME。"""
import re
import sys

R = 'F:/OpenASH2605/'
args = sys.argv[1:]


def arg(name, default=None):
    return args[args.index(name) + 1] if name in args and len(args) > args.index(name) + 1 else default


NAME, ARCH, DESC = arg('--name'), arg('--arch'), arg('--desc', '')
PARAMS = arg('--params', '105494237')
MEM = arg('--mem', '')
assert MEM == '' or MEM.isdigit(), '--mem must be a positive integer (the expected number of MEM heads in the smoke unit test)'
UP = (NAME or '').upper()
KEY = 'full_%s_80k' % ARCH
assert NAME and ARCH and re.fullmatch(r'[a-z0-9_]+', NAME) and re.fullmatch(r'[A-Za-z0-9_]+', ARCH) and PARAMS.isdigit(), \
    'usage: gen_dyvar.py --name <lowercase name> --arch <arch> --desc "<short description>" [--params N] [--check | --measure]'
MEASURE, CHECK = '--measure' in args, '--check' in args
out, fail, seen = {}, [], {}


def rep(s, old, new, n, tag):
    c = s.count(old)
    seen[tag] = c
    if not MEASURE and c != n:
        fail.append('%s: expected %d, found %d for %r' % (tag, n, c, old[:70]))
        return s
    return s.replace(old, new)


def stray(t):
    pat = r'dyi|DYI'
    return [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if re.search(pat, ln)]


# 期望的出现次数（dyi 的脚本里量得；脚本被改动后这里会对不上并中止）
EXPECT = {'chain-head': 1, 'chain-arch': 3, 'chain-name': 42, 'chain-upper': 2, 'chain-verdict': 1, 'chain-keys': 1,
          'smoke-title': 1, 'smoke-arch': 5, 'smoke-name': 15, 'smoke-upper': 3, 'smoke-mem': 1,
          'bench-name': 9, 'sup-name': 11, 'drv-name': 7, 'drv-desc': 1}

# ---- chain ----
s = open(R + 'chain_dyi.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_%(n)s.sh — %(d)s。%(n)s = 与 dy@80k 逐项相同的协议与数值路径（六个加速开关 + 融合 AdamW；bs32 × 80k 步；数据顺序 span 种子 23；\n'
          '#   默认初始化种子 2024），arch %(a)s。\n'
          '#   → 官方四探针 bench（dy@80k、dyR@80k、GDN 公平配方 full_gdn_bs32_160k 作参照）→ L=2048 逐位置探针 → 判读（verdict_dyvar.py，判据模板同 dyi 的预注册）。\n'
          '#   预注册见 REPORT_v35.md。发射条件：放行标记 E:\\OpenASH_loom\\%(U)s_GO（预注册提交后才放）。阶段 0 在空闲 GPU 上跑冒烟（smoke_%(n)s.sh 自己写\n'
          '#   smoke_%(n)s.out），失败则不发射。40k 守门线与 dy 相同（dmn@80k 第 40000 步 × 1.10）。由 gen_dyvar.py 从 chain_dyi.sh 生成。\n'
          % {'n': NAME, 'a': ARCH, 'U': UP, 'd': DESC})
t = rep(body, '# ---- A. dyi（dy + MEM 键里身份段占一半能量；默认种子 2024 = 与 dy@80k 相同的初始权重）：从头训练 80k 步',
        '# ---- A. %s（%s；默认种子 2024 = 与 dy@80k 相同的初始权重）：从头训练 80k 步' % (NAME, DESC), EXPECT['chain-head'], 'chain-head')
t = rep(t, 'v53dyi', ARCH, EXPECT['chain-arch'], 'chain-arch')
t = rep(t, 'wsl_venv/bin/python -u verdict_dyi.py',
        'env DYV_KEY=%s DYV_RESULTS=v35_release/results/longrange_results_%s.json DYV_POS2048=v35_release/results/pos2048_%s.json '
        'wsl_venv/bin/python -u verdict_dyvar.py' % (KEY, NAME, NAME), EXPECT['chain-verdict'], 'chain-verdict')
t = rep(t, 'dyi', NAME, EXPECT['chain-name'], 'chain-name')
t = rep(t, 'DYI', UP, EXPECT['chain-upper'], 'chain-upper')
t = rep(t, 'BENCH_KEYS="%s,full_v53dy_80k,full_v53dy_s2_80k,full_gdn_bs32_160k"' % KEY,
        'BENCH_KEYS="%s,full_v53dy_80k,full_v53dy_s2_80k,full_gdn_bs32_160k"' % KEY, EXPECT['chain-keys'], 'chain-keys')
if not fail:
    _st = stray(t)
    assert not _st, 'chain: stray dyi names outside comments: %r' % _st
out['chain_%s.sh' % NAME] = header + t

# ---- smoke ----
s = open(R + 'smoke_dyi.sh', encoding='utf-8').read()
t = rep(s, 'dyi（dy + MEM 键里身份段占一半能量）', '%s（%s）' % (NAME, DESC), EXPECT['smoke-title'], 'smoke-title')
t = rep(t, 'v53dyi', ARCH, EXPECT['smoke-arch'], 'smoke-arch')
t = rep(t, 'LEAN_EXPECTED_PARAMS=105494237', 'LEAN_EXPECTED_PARAMS=%s' % PARAMS, 1, 'smoke-params')
t = rep(t, 'LEAN_EXPECTED_PARAMS=%s LEAN_EXPECTED_EM=full' % PARAMS,
        'LEAN_EXPECTED_PARAMS=%s LEAN_EXPECTED_EM=full' % PARAMS + (' LEAN_EXPECTED_MEM=%s' % MEM if MEM else ''), 1, 'smoke-mem')
t = rep(t, 'dyi', NAME, EXPECT['smoke-name'], 'smoke-name')
t = rep(t, 'DYI', UP, EXPECT['smoke-upper'], 'smoke-upper')
if not fail:
    _st = stray(t)
    assert not _st, 'smoke: stray dyi names outside comments: %r' % _st
out['smoke_%s.sh' % NAME] = t

# ---- bench runner ----
s = open(R + 'run_dyi_bench.sh', encoding='utf-8').read()
t = rep(s, 'dyi', NAME, EXPECT['bench-name'], 'bench-name')
assert not stray(t), 'bench: stray dyi names'
out['run_%s_bench.sh' % NAME] = t

# ---- supervisor ----
s = open(R + 'dyi_supervise.sh', encoding='utf-8').read()
t = rep(s, 'dyi', NAME, EXPECT['sup-name'], 'sup-name')
assert not stray(t), 'sup: stray dyi names'
out['%s_supervise.sh' % NAME] = t

# ---- driver ----
s = open(R + 'dyi_driver.ps1', encoding='utf-8').read()
t = rep(s, '# dyi_driver.ps1 - Windows-side driver for the dyi chain (dyi = dy with the identity segment of the MEM keys holding half of the key energy; the same initial weights as dy@80k; 80k steps;',
        '# %s_driver.ps1 - Windows-side driver for the %s chain (%s; the same initial weights and data order as dy@80k; 80k steps;' % (NAME, NAME, DESC),
        EXPECT['drv-desc'], 'drv-desc')
t = rep(t, 'dyi', NAME, EXPECT['drv-name'], 'drv-name')
assert not stray(t), 'drv: stray dyi names'
out['%s_driver.ps1' % NAME] = t

if MEASURE:
    print('measured occurrence counts (paste into EXPECT):')
    for k in sorted(seen):
        print('   %-15s %d' % (k, seen[k]))
    sys.exit(0)
if fail:
    print('FAILED (nothing written):')
    for f in fail:
        print('  ', f)
    sys.exit(1)
if CHECK:
    print('check only: every replacement matched its expected count; no stray dyi names; nothing written')
    for k, v in out.items():
        print('   would write %s (%d lines)' % (k, len(v.splitlines())))
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
