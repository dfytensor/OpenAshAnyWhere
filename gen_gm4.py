# -*- coding: utf-8 -*-
"""gen_gm4.py — 一次性生成器（跑一次）：由 GM-3 的链脚本生成 GM-4（gm4 = gdnm3 + MEM 键里身份段的能量占比 0.5 → 0.35）的链脚本。
    与 gen_gm3.py 同一套做法：每处替换都作用在上一步的结果上并核对出现次数，对不上就中止、不写任何文件；每个文件生成后自查非注释行里
    不得残留 GM-3 的名字（chain 的 BENCH_KEYS 里两个 GM-3 参照键是唯一允许的）。--check 只核对不写。
    与 GM-3 的链的差别只有：名字、arch / 目录键、FAIR_CONTESTANT、BENCH_KEYS（参照 = GDN 公平配方、dmk@160k、GM-3 与 GM-3R 同场参照），
    以及判读之后多跑一个 verdict_gm4_extra.py（相对 GM-3 两种子的改良读法；预注册里写明不是判据，所以它失败不让链失败，只记退出码）。"""
import re
import sys

R = 'F:/OpenASH2605/'
out, fail = {}, []
CHECK = '--check' in sys.argv


def rep(s, old, new, n, tag):
    c = s.count(old)
    if c != n:
        fail.append('%s: expected %d, found %d for %r' % (tag, n, c, old[:70]))
        return s
    return s.replace(old, new)


def stray(t, pattern, allow=''):
    return [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if re.search(pattern, ln.replace(allow, ''))]


REFS = 'full_gdnm4_160k,full_gdn_bs32_160k,full_v53dmk_160k,full_gdnm3_160k,full_gdnm3_s2_160k'

# ---- chain ----
s = open(R + 'chain_gm3.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_gm4.sh — GM-4：gm4（arch gdnm4）= gm3（官方 FLA GDN 的主干 + OpenASH 的 MEM 头旁路，读出归一化；MEM 键里的身份段与学习\n'
          '#   扩展段各自归一化后按 sqrt(占比) 拼接）只改一处：身份段的能量占比 0.5 → 0.35（按「GM-4 的选择规则」，由 GM-3 / GM-3R 上推理时的占比扫描定）。\n'
          '#   对 GDN 公平配方那一臂（FAIR-1 的 A 臂）的配对对局：协议与 GM-3 / GM-3R 逐项相同（bs32、span 种子 23、160k 步、同数据顺序、\n'
          '#   同学习率调度、每 8000 步在 384 / 1024 / 2048 三个长度上验证；默认初始化种子 2024 = 与 GM-3 相同的初始权重）。\n'
          '#   → 官方四探针 bench（GDN 公平配方、dmk@160k、GM-3 与 GM-3R 同场参照）→ L=2048 逐位置探针 → 判读（verdict_fair.py 以 FAIR_CONTESTANT=gdnm4\n'
          '#   运行；再跑 verdict_gm4_extra.py：召回为主的判读 + 相对 GM-3 两种子的改良读法）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：GM-4」。发射条件：放行标记 E:\\OpenASH_loom\\GM4_GO（预注册提交后才放）。阶段 0 在空闲 GPU 上\n'
          '#   跑冒烟（smoke_gm4.sh 自己写 smoke_gm4.out），失败则不发射。40k 守门线同 GM-3（GDN 同步数 × 1.05 = 8.526）。由 gen_gm4.py 从 chain_gm3.sh 生成。\n')
t = rep(body, 'gm3_status.txt', 'gm4_status.txt', 1, 'chain')
t = rep(t, 'GM3_GO', 'GM4_GO', 1, 'chain')
t = re.sub(r'\bgm3\b', 'gm4', t)
t = rep(t, 'train_arm gm4 gdnm3 full_gdnm3_160k', 'train_arm gm4 gdnm4 full_gdnm4_160k', 1, 'chain')
t = rep(t, 'FAIR_CONTESTANT=gdnm3 ', 'FAIR_CONTESTANT=gdnm4 ', 1, 'chain')
t = rep(t, 'BENCH_KEYS="full_gdnm3_160k,full_gdn_bs32_160k,full_gdnm2_160k,full_v53dmk_160k,full_v53dy_80k"',
        'BENCH_KEYS="%s"' % REFS, 1, 'chain')
t = rep(t, 'smoke_gm3.out', 'smoke_gm4.out', 3, 'chain')
t = rep(t, 'smoke_gm3.run', 'smoke_gm4.run', 1, 'chain')
t = rep(t, 'smoke_gm3.sh', 'smoke_gm4.sh', 1, 'chain')
t = rep(t, 'GM3 SMOKE PASS', 'GM4 SMOKE PASS', 1, 'chain')
t = rep(t, 'probe_gm3_bench', 'probe_gm4_bench', 2, 'chain')
t = rep(t, 'run_gm3_bench.sh', 'run_gm4_bench.sh', 1, 'chain')
t = rep(t, 'pos2048_gm3.json', 'pos2048_gm4.json', 2, 'chain')
t = rep(t, 'longrange_results_gm3.json', 'longrange_results_gm4.json', 1, 'chain')
t = rep(t, 'verdict_gm3.out', 'verdict_gm4.out', 2, 'chain')
t = rep(t, '''echo "gm4 chain DONE $(date '+%F %T')" >> "$ST"
''', '''# ---- D. 相对 GM-3 两种子的改良读法（预注册里写明不是判据：失败不让链失败，只记退出码）----
wsl_venv/bin/python -u verdict_gm4_extra.py > verdict_gm4_extra.out 2>&1
echo "gm4 VERDICT_EXTRA exit=$? $(date '+%F %T')" >> "$ST"
echo "gm4 chain DONE $(date '+%F %T')" >> "$ST"
''', 1, 'chain')
if not fail:
    _st = stray(t, r'gm3|gdnm3|GM3_GO', allow='full_gdnm3_160k,full_gdnm3_s2_160k')
    assert not _st, 'chain: stray GM-3 names outside comments: %r' % _st      # bench 里的两个 GM-3 参照键是唯一允许的
out['chain_gm4.sh'] = header + t

# ---- smoke ----
s = open(R + 'smoke_gm3.sh', encoding='utf-8').read()
t = rep(s, '# smoke_gm.sh — GM-1（GDN 主干 + MEM 头，gdnm）的冒烟：单元测试 + 300 步训练（含三个长度的验证与续训存档）。\n'
           '#   本脚本的全部输出（含结论）写 smoke_gm3.out——chain_gm.sh 盯着并在最后检查的就是这个文件。GPU 空闲时约 3 分钟。\n',
        '# smoke_gm4.sh — GM-4（arch gdnm4 = gdnm3 + MEM 键里身份段的能量占比 0.35）的冒烟：单元测试 + 300 步训练（含三个长度的验证与续训存档）。\n'
        '#   本脚本的全部输出（含结论）写 smoke_gm4.out——chain_gm4.sh 盯着并在最后检查的就是这个文件。GPU 空闲时约 4 分钟。\n', 1, 'smoke-header')
t = rep(t, 'smoke_gm3.out', 'smoke_gm4.out', 1, 'smoke')             # 文件头里的那一处已随上面的文件头替换掉
t = rep(t, 'smoke_gm3_train.out', 'smoke_gm4_train.out', 6, 'smoke')
t = rep(t, '_smoke_gm3', '_smoke_gm4', 1, 'smoke')
t = rep(t, '--arch gdnm3', '--arch gdnm4', 2, 'smoke')
t = rep(t, 'GM3 SMOKE PASS', 'GM4 SMOKE PASS', 1, 'smoke')
t = rep(t, 'GM3 SMOKE FAIL', 'GM4 SMOKE FAIL', 1, 'smoke')
t = rep(t, 'GDNM_VARIANT=gdnm3 ', 'GDNM_VARIANT=gdnm4 ', 1, 'smoke')
t = rep(t, 'test_gdn_mem3.out', 'test_gdn_mem4.out', 3, 'smoke')
if not fail:
    _st = stray(t, r'gm3|gdnm3|GM3|test_gdn_mem3')
    assert not _st, 'smoke: stray GM-3 names outside comments: %r' % _st
out['smoke_gm4.sh'] = t

# ---- bench runner ----
s = open(R + 'run_gm3_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_gm3_bench.sh', 'run_gm4_bench.sh', 1, 'bench')
t = rep(t, 'GM-3', 'GM-4', 1, 'bench')
t = rep(t, 'probe_gm3_bench.out', 'probe_gm4_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_gm3.json', 'longrange_results_gm4.json', 3, 'bench')
if not fail:
    assert not stray(t, r'gm3'), 'bench: stray GM-3 names'
out['run_gm4_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'gm3_supervise.sh', encoding='utf-8').read()
t = rep(s, 'gm3_supervise.sh', 'gm4_supervise.sh', 1, 'sup')
t = rep(t, 'GM-3', 'GM-4', 1, 'sup')
t = rep(t, 'gm3_status.txt', 'gm4_status.txt', 1, 'sup')
t = rep(t, 'gm3 chain DONE|gm3 chain FAILED', 'gm4 chain DONE|gm4 chain FAILED', 1, 'sup')
t = rep(t, 'bash chain_gm3.sh', 'bash chain_gm4.sh', 3, 'sup')
t = rep(t, 'gm3 supervisor:', 'gm4 supervisor:', 3, 'sup')
if not fail:
    assert not stray(t, r'gm3'), 'sup: stray GM-3 names'
out['gm4_supervise.sh'] = t

# ---- driver ----
s = open(R + 'gm3_driver.ps1', encoding='utf-8').read()
t = rep(s, 'gm3_driver.ps1', 'gm4_driver.ps1', 1, 'drv')
t = rep(t, 'GM-3 chain (gm3 = GM-2 with the identity lanes forced to half of the MEM key energy, with the same',
        'GM-4 chain (gm4 = GM-3 with the identity share of the MEM keys set to 0.35 instead of 0.5, with the same', 1, 'drv')
t = rep(t, 'relaunches chain_fair.sh', 'relaunches chain_gm4.sh', 1, 'drv')
t = rep(t, '#   The chain needs about 6.5 hours (one 160k run at about 139 ms per step + smoke and bench); 270 ticks x 2 min = 9 h.',
        '#   The chain needs about 7 hours (one 160k run at about 140-165 ms per step + smoke and bench); 270 ticks x 2 min = 9 h.', 1, 'drv')
t = rep(t, 'gm3_supervise.sh', 'gm4_supervise.sh', 1, 'drv')
t = rep(t, 'gm3 chain DONE|gm3 chain FAILED', 'gm4 chain DONE|gm4 chain FAILED', 1, 'drv')
t = rep(t, 'gm3_status.txt', 'gm4_status.txt', 1, 'drv')
t = rep(t, 'verdict_gm3.out', 'verdict_gm4.out', 1, 'drv')
t = rep(t, '=== gm3 status (tail) ===', '=== gm4 status (tail) ===', 1, 'drv')
if not fail:
    assert not stray(t, r'gm3'), 'drv: stray GM-3 names'
out['gm4_driver.ps1'] = t

if fail:
    print('FAILED (nothing written):')
    for f in fail:
        print('  ', f)
    sys.exit(1)
if CHECK:
    print('check only: every replacement matched its expected count; no stray GM-3 names; nothing written')
    for k, v in out.items():
        print('   would write %s (%d lines)' % (k, len(v.splitlines())))
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
