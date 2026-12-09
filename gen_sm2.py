# -*- coding: utf-8 -*-
"""gen_sm2.py — 一次性生成器（跑一次）：由 SM-1 的脚本生成 SM-2（更小的侧记忆升级：dw = dy + 侧记忆 4 头 × 256，FFN 缩到 1408；
   对照臂 zd 只缩 FFN）的链脚本。每处替换都核对出现次数，对不上就中止、不写任何文件；每个文件生成后自查非注释行里
   不得残留 SM-1 的名字。run_smoke_sm2.sh 是手写的（两条臂的名字与参数数目），不在这里生成。"""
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
    pat = (r'(?<![A-Za-z0-9_])(sm|dz|zc)(?![A-Za-z0-9_])|v53dz|v53zc|sm1|SM-1|smoke_sm\.|run_sm_|_sm\.sh|sm_status|SM_GO(?!2)')
    return [ln.strip()[:120] for ln in re.sub(r'"""[\s\S]*?"""', '""', re.sub(r'#.*', '', t)).splitlines() if re.search(pat, ln)]


# ---- chain ----
s = open(R + 'chain_sm.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_sm2.sh — SM-2：更小的侧记忆升级。A 臂 dw（v53dw = dy + 侧记忆 4 头 × 256，MoE 专家隐层缩到 1408，104,994,557）\n'
          '#   对 dy@80k（LEAN-2 训好的那一档）的配对筛选：80k 步 = 2 epochs，同配方、同数据顺序、同数值路径（TF3 配置的六个开关）。\n'
          '#   B 臂 zd（v53zd = dy 只把专家隐层缩到 1408）是对照，把 FFN 缩小的代价从内存的效应里分离出来；按预注册，\n'
          '#   只在 dw 没有比 dy 好 ≥ 2% 时才跑（sm2_stage1.py）。之后官方四探针 bench → L=2048 逐位置探针 → 判读（verdict_sm2.py）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：SM-2」。发射条件：放行标记 E:\\OpenASH_loom\\SM2_GO（预注册提交后才放）。\n'
          '#   阶段 0 在空闲 GPU 上跑冒烟（smoke_sm2.sh 自己写 smoke_sm2.out），失败则不发射。续训存档每 4000 步、崩溃自动续训（≤8 次）、\n'
          '#   两段式看门狗；两条臂都有 40k 守门（只杀不捧）：第 40000 步的验证 ppl 超过 dy@80k 同步数的 +5% 即终止。\n'
          '#   由 gen_sm2.py 从 chain_sm.sh（SM-1）生成。\n')
t = rep(body, r'\bsm\b', 'sm2', 30, 'chain')
t = rep(t, 'sm_status.txt', 'sm2_status.txt', 1, 'chain')
t = rep(t, 'SM_GO', 'SM2_GO', 1, 'chain')
t = rep(t, 'smoke_sm.out', 'smoke_sm2.out', 3, 'chain')
t = rep(t, 'smoke_sm.run', 'smoke_sm2.run', 1, 'chain')
t = rep(t, 'smoke_sm.sh', 'smoke_sm2.sh', 1, 'chain')
t = rep(t, 'SM SMOKE PASS', 'SM2 SMOKE PASS', 1, 'chain')
t = rep(t, 'probe_sm_bench', 'probe_sm2_bench', 2, 'chain')
t = rep(t, 'run_sm_bench.sh', 'run_sm2_bench.sh', 1, 'chain')
t = rep(t, 'verdict_sm', 'verdict_sm2', 3, 'chain')
t = rep(t, 'pos2048_sm1.json', 'pos2048_sm2.json', 1, 'chain')
t = rep(t, 'sm_stage1.py', 'sm2_stage1.py', 1, 'chain')
t = rep(t, r'\bdz\b', 'dw', 6, 'chain')
t = rep(t, r'\bzc\b', 'zd', 4, 'chain')
t = rep(t, 'v53dz', 'v53dw', 5, 'chain')
t = rep(t, 'v53zc', 'v53zd', 4, 'chain')
_st = stray(t)
assert not _st, 'chain: stray SM-1 names outside comments: %r' % _st
assert not fail, 'chain: count mismatches: %r' % fail
out['chain_sm2.sh'] = header + t

# ---- smoke ----
s = open(R + 'smoke_sm.sh', encoding='utf-8').read()
t = 'smoke_sm2.sh — SM-2 两条臂的冒烟包装。本脚本的全部输出（含结论）写 smoke_sm2.out——chain_sm2.sh 盯着并在最后检查的就是这个文件。\n' \
    '#   两条臂各跑 smoke_lean.py（参数与开关、解码一致性、续块一致性、融合对 eager、一步训练），开关 = TF3 配置。\n' \
    '#   v53dw = dy + 侧记忆 4 头 × 256（FFN 缩到 1408）；v53zd = 对照臂，只把 FFF 缩到 1408。输出 smoke_<arch>.out。\n'
t = '#!/bin/bash\n# ' + t.replace('FFF', 'FFN') + s[s.index('cd /mnt/f/OpenASH2605'):]
t = rep(t, 'smoke_sm.out', 'smoke_sm2.out', 1, 'smoke')
t = rep(t, 'run_smoke_sm.sh', 'run_smoke_sm2.sh', 1, 'smoke')
t = rep(t, 'smoke_v53dz.out', 'smoke_v53dw.out', 1, 'smoke')
t = rep(t, 'smoke_v53zc.out', 'smoke_v53zd.out', 1, 'smoke')
t = rep(t, 'SM SMOKE PASS', 'SM2 SMOKE PASS', 1, 'smoke')
t = rep(t, 'SM SMOKE FAIL', 'SM2 SMOKE FAIL', 1, 'smoke')
assert not fail, 'smoke: count mismatches: %r' % fail
assert not stray(t), 'smoke: stray SM-1 names outside comments: %r' % stray(t)
out['smoke_sm2.sh'] = t

# ---- bench runner ----
s = open(R + 'run_sm_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_sm_bench.sh', 'run_sm2_bench.sh', 1, 'bench')
t = rep(t, 'SM-1', 'SM-2', 1, 'bench')
t = rep(t, 'probe_sm_bench.out', 'probe_sm2_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_sm1.json', 'longrange_results_sm2.json', 3, 'bench')
assert not stray(t), 'bench: stray SM-1 names: %r' % stray(t)
out['run_sm2_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'sm_supervise.sh', encoding='utf-8').read()
t = rep(s, 'sm_supervise.sh', 'sm2_supervise.sh', 1, 'sup')
t = rep(t, 'SM-1', 'SM-2', 1, 'sup')
t = rep(t, 'sm_status.txt', 'sm2_status.txt', 1, 'sup')
t = rep(t, 'chain_sm.sh', 'chain_sm2.sh', 3, 'sup')
t = rep(t, 'sm chain DONE|sm chain FAILED', 'sm2 chain DONE|sm2 chain FAILED', 2, 'sup')
t = rep(t, 'sm supervisor:', 'sm2 supervisor:', 3, 'sup')
assert not stray(t), 'sup: stray SM-1 names: %r' % stray(t)
out['sm2_supervise.sh'] = t

# ---- verdict ----
s = open(R + 'verdict_sm.py', encoding='utf-8').read()
t = rep(s, r'\bdz\b', 'dw', 22, 'verdict')
t = rep(t, r'\bzc\b', 'zd', 10, 'verdict')
t = rep(t, '"""verdict_sm.py — ', '"""verdict_sm2.py — ', 1, 'verdict')
t = rep(t, 'v53dz', 'v53dw', 2, 'verdict')
t = rep(t, 'v53zc', 'v53zd', 2, 'verdict')
t = rep(t, '_sm1.json', '_sm2.json', 2, 'verdict')
t = rep(t, 'SM-1', 'SM-2', 2, 'verdict')
t = rep(t, '105,495,067', '104,994,557', 1, 'verdict')
t = rep(t, '87,784,157', '95,163,357', 1, 'verdict')
t = rep(t, '1088', '1408', 2, 'verdict')
t = rep(t, '6 头 × 256', '4 头 × 256', 1, 'verdict')
t = rep(t, '侧记忆升级换来', '更小的侧记忆升级换来', 1, 'verdict')
t = rep(t, '2026-12-09 发射前', '2026-12-10 发射前', 1, 'verdict')
assert not stray(t), 'verdict: stray SM-1 names outside docstrings: %r' % stray(t)
out['verdict_sm2.py'] = t

# ---- stage 1 ----
s = open(R + 'sm_stage1.py', encoding='utf-8').read()
t = rep(s, 'full_v53dz_80k', 'full_v53dw_80k', 1, 'stage1')
t = rep(t, 'chain_sm.sh', 'chain_sm2.sh', 1, 'stage1')
t = rep(t, 'dz', 'dw', 2, 'stage1')
out['sm2_stage1.py'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
