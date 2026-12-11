# -*- coding: utf-8 -*-
"""gen_dyi.py — 一次性生成器（跑一次；在 add_idshare.py 打上补丁、回归通过之后）：由 dyR 的链脚本生成 dyi（dy + MEM 键里身份段
    占一半能量，arch v53dyi，默认种子 2024 = 与 dy@80k 相同的初始权重，80k 步）的链脚本、冒烟、bench 脚本、监督脚本与 Windows 侧驱动。
    每处替换都核对出现次数，对不上就中止、不写任何文件；生成后自查非注释行里不得残留 dyR 的名字。
    verdict_dyi.py 是手写的（判据在 dyR 的判读出来之后预注册）。"""
import re
import sys

R = 'F:/OpenASH2605/'
out, fail = {}, []


def rep(s, old, new, n, tag):
    c = s.count(old)
    if c != n:
        fail.append('%s: expected %d, found %d for %r' % (tag, n, c, old[:70]))
        return s
    return s.replace(old, new)


def stray(t, extra=''):
    # init_seed is added to the pattern only where it must be absent (the chain of a default-seed run)
    pat = r'(?<![A-Za-z0-9_])dys(?![A-Za-z0-9_])|smoke_dys|probe_dys|verdict_dys|chain_dys|DYS_GO|dys_status|dyR' + extra
    return [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if re.search(pat, ln)]


# ---- chain ----
s = open(R + 'chain_dys.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_dyi.sh — dyi：dy + MEM 键里身份段占一半能量（GM-3 的发现搬进 dm 系）。dyi = 与 dy@80k 逐项相同的模型、数值路径与协议\n'
          '#   （arch v53dyi：5 层、键宽 256、MEM 3 + WRITE 5、侧记忆 4×96、满秩词嵌入、无位置嵌入；六个加速开关 + 融合 AdamW；bs32 × 80k 步），\n'
          '#   只多一个构造开关 mem_identity_share=0.5：MEM 头的键由「96 维身份 + 160 维学习扩展联合归一化」改成两段各自归一化后按 sqrt(0.5) 拼接。\n'
          '#   默认初始化种子 2024 = 与 dy@80k 相同的初始权重；数据顺序（span 种子 23）不变——与 dy@80k 是「同初始权重、同数据、只差一个开关」的配对。\n'
          '#   → 官方四探针 bench（dy@80k、dyR@80k、GDN 公平配方 full_gdn_bs32_160k 作参照）→ L=2048 逐位置探针 → 判读（verdict_dyi.py）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：dyi」。发射条件：放行标记 E:\\OpenASH_loom\\DYI_GO（预注册提交后才放）。\n'
          '#   阶段 0 在空闲 GPU 上跑冒烟（smoke_dyi.sh 自己写 smoke_dyi.out），失败则不发射。40k 守门线与 dy 相同（dmn@80k 第 40000 步 × 1.10）。\n'
          '#   由 gen_dyi.py 从 chain_dys.sh 生成。\n')
t = rep(body, 'dys', 'dyi', 43, 'chain')
t = rep(t, 'DYS_GO', 'DYI_GO', 1, 'chain-go')
t = rep(t, 'full_v53dy_s2_80k', 'full_v53dyi_80k', 2, 'chain-dir')
# the reference rows fixed in the pre-registration: dy@80k, dyR@80k and the fair-recipe GDN (dmn@80k is dropped)
t = rep(t, 'BENCH_KEYS="full_v53dyi_80k,full_v53dy_80k,full_gdn_bs32_160k,full_v53dmn_80k"',
        'BENCH_KEYS="full_v53dyi_80k,full_v53dy_80k,full_v53dy_s2_80k,full_gdn_bs32_160k"', 1, 'chain-keys')
t = rep(t, ' --init_seed 2025', '', 1, 'chain-seed')
t = rep(t, 'train_arm dyi v53dy ', 'train_arm dyi v53dyi ', 1, 'chain-arch')
t = rep(t, 'DYS SMOKE PASS', 'DYI SMOKE PASS', 1, 'chain-smoke')
t = rep(t, '# ---- A. dyR（dy 的复现种子，--init_seed 2025）：从头训练 80k 步（守门线 = dmn@80k 第 40000 步的验证 ppl × 1.10）----',
        '# ---- A. dyi（dy + MEM 键里身份段占一半能量；默认种子 2024 = 与 dy@80k 相同的初始权重）：从头训练 80k 步'
        '（守门线 = dmn@80k 第 40000 步的验证 ppl × 1.10）----', 1, 'chain-head')
assert not fail, 'chain: count mismatches: %r' % fail
_st = stray(t, '|init_seed')
assert not _st, 'chain: stray dyR names outside comments: %r' % _st
assert 'v53dyi' in t and 'DYI_GO' in t and 'verdict_dyi.py' in t and 'bash smoke_dyi.sh' in t
out['chain_dyi.sh'] = header + t

# ---- smoke ----
s = open(R + 'smoke_dys.sh', encoding='utf-8').read()
t = rep(s, 'dys', 'dyi', 15, 'smoke')
t = rep(t, 'DYS', 'DYI', 3, 'smoke-upper')
t = rep(t, 'v53dy', 'v53dyi', 5, 'smoke-arch')
t = rep(t, 'SEED="${1:-2025}"', 'SEED="${1:-2024}"', 1, 'smoke-seed')
t = rep(t, 'dyR（dy 的复现种子）', 'dyi（dy + MEM 键里身份段占一半能量）', 1, 'smoke-title')
t = rep(t, '默认 2025', '默认 2024', 1, 'smoke-default')
assert not fail, 'smoke: count mismatches: %r' % fail
assert not stray(t), 'smoke: stray dyR names: %r' % stray(t)
out['smoke_dyi.sh'] = t

# ---- bench runner ----
s = open(R + 'run_dys_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_dys_bench.sh', 'run_dyi_bench.sh', 1, 'bench')
t = rep(t, 'dyR', 'dyi', 1, 'bench')
t = rep(t, 'probe_dys_bench.out', 'probe_dyi_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_dys.json', 'longrange_results_dyi.json', 3, 'bench')
assert not fail, 'bench: count mismatches: %r' % fail
assert not stray(t), 'bench: stray dyR names: %r' % stray(t)
out['run_dyi_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'dys_supervise.sh', encoding='utf-8').read()
t = rep(s, 'dys', 'dyi', 10, 'sup')
t = rep(t, 'dyR', 'dyi', 1, 'sup')
assert not fail, 'sup: count mismatches: %r' % fail
assert not stray(t), 'sup: stray dyR names: %r' % stray(t)
out['dyi_supervise.sh'] = t

# ---- driver ----
s = open(R + 'dys_driver.ps1', encoding='utf-8').read()
t = rep(s, 'dys', 'dyi', 8, 'drv')
t = rep(t, 'dyR', 'dyi', 1, 'drv')
t = rep(t, 'dy = the same model and protocol as dy@80k, initialisation seed 2025 instead of 2024, same data order; 80k steps;',
        'dyi = dy with the identity segment of the MEM keys holding half of the key energy; the same initial weights as dy@80k; 80k steps;', 1, 'drv-desc')
assert not fail, 'drv: count mismatches: %r' % fail
assert not stray(t), 'drv: stray dyR names: %r' % stray(t)
out['dyi_driver.ps1'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
if '--check' in sys.argv:
    print('check only: every replacement matched its expected count; nothing written')
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
