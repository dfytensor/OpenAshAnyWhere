# -*- coding: utf-8 -*-
"""gen_gm3.py — 一次性生成器（跑一次）：由 GM-2 的链脚本生成 GM-3（gm3 = gm2 + MEM 键里身份段强制占一半能量）的链脚本。
   每处替换都核对出现次数，对不上就中止、不写任何文件；每个文件生成后自查非注释行里不得残留 GM-2 的名字。
   （gen_gm2.py 的教训：每一步替换都作用在原文上，只有最后几处生效。这里每一步都作用在上一步的结果上，并且逐文件自查。）"""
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


def stray(t, pattern, allow=''):
    return [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines() if re.search(pattern, ln.replace(allow, ''))]


# ---- chain ----
s = open(R + 'chain_gm2.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_gm3.sh — GM-3：gm3（arch gdnm3）= gm2（官方 FLA GDN 的主干 + OpenASH 的 MEM 头旁路，读出归一化）再加一处改动：\n'
          '#   MEM 键里的身份段（码本）与学习扩展段各自归一化后按 sqrt(占比) 拼接，身份段恰占一半能量（gm2 训练结束时只有 0.4%–0.7%）。\n'
          '#   对 GDN 公平配方那一臂（FAIR-1 的 A 臂）的配对对局：协议逐项相同（bs32、span 种子 23、160k 步、同数据顺序、\n'
          '#   同学习率调度、每 8000 步在 384 / 1024 / 2048 三个长度上验证）。\n'
          '#   → 官方四探针 bench（含 gm2@160k 作参照；gm@160k 的终检已不存在，见下）→ L=2048 逐位置探针 → 判读（verdict_fair.py 以 FAIR_CONTESTANT=gdnm3 运行）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：GM-3」（用户裁定重开；GM-3 再不过，这条线不再重开）。\n'
          '#   发射条件：放行标记 E:\\OpenASH_loom\\GM3_GO（预注册提交后才放）。阶段 0 在空闲 GPU 上跑冒烟（smoke_gm3.sh 自己写\n'
          '#   smoke_gm3.out），失败则不发射。40k 守门线同 GM-1 / GM-2（GDN 同步数 × 1.05）。由 gen_gm3.py 从 chain_gm2.sh 生成。\n')
t = rep(body, 'gm2_status.txt', 'gm3_status.txt', 1, 'chain')
t = rep(t, 'GM2_GO', 'GM3_GO', 1, 'chain')
t = re.sub(r'\bgm2\b', 'gm3', t)
t = rep(t, 'train_arm gm3 gdnm2 full_gdnm2_160k', 'train_arm gm3 gdnm3 full_gdnm3_160k', 1, 'chain')
t = rep(t, 'FAIR_CONTESTANT=gdnm2 ', 'FAIR_CONTESTANT=gdnm3 ', 1, 'chain')
t = rep(t, 'BENCH_KEYS="full_gdnm2_160k,full_gdn_bs32_160k,full_gdnm_160k,', 'BENCH_KEYS="full_gdnm3_160k,full_gdn_bs32_160k,full_gdnm2_160k,', 1, 'chain')
t = rep(t, '  export BENCH_KEYS="full_gdnm3_160k,',
        '  # 2026-12-09：GM-1 的终检（full_gdnm_160k/model.pt，未通过、已判读归档）在腾 E: 盘空间时被删，且无别处副本——\n'
        '  #   不能再作现场参照，从 BENCH_KEYS 去掉；它的归档数字仍在 v35_release/results/ 与报告里。\n'
        '  export BENCH_KEYS="full_gdnm3_160k,', 1, 'chain')
t = rep(t, 'smoke_gm2.out', 'smoke_gm3.out', 3, 'chain')
t = rep(t, 'smoke_gm2.run', 'smoke_gm3.run', 1, 'chain')
t = rep(t, 'smoke_gm2.sh', 'smoke_gm3.sh', 1, 'chain')
t = rep(t, 'GM2 SMOKE PASS', 'GM3 SMOKE PASS', 1, 'chain')
t = rep(t, 'probe_gm2_bench', 'probe_gm3_bench', 2, 'chain')
t = rep(t, 'run_gm2_bench.sh', 'run_gm3_bench.sh', 1, 'chain')
t = rep(t, 'pos2048_gm2.json', 'pos2048_gm3.json', 2, 'chain')
t = rep(t, 'longrange_results_gm2.json', 'longrange_results_gm3.json', 1, 'chain')
t = rep(t, 'verdict_gm2.out', 'verdict_gm3.out', 2, 'chain')
_st = stray(t, r'gm2|gdnm2|GM2_GO', allow='full_gdnm2_160k,')
assert not _st, 'chain: stray GM-2 names outside comments: %r' % _st      # bench 里的 gm2@160k 参照键是唯一允许的
out['chain_gm3.sh'] = header + t

# ---- smoke ----
s = open(R + 'smoke_gm2.sh', encoding='utf-8').read()
t = rep(s, 'smoke_gm2.out', 'smoke_gm3.out', 2, 'smoke')
t = rep(t, 'smoke_gm2_train.out', 'smoke_gm3_train.out', 6, 'smoke')
t = rep(t, '_smoke_gm2', '_smoke_gm3', 1, 'smoke')
t = rep(t, '--arch gdnm2', '--arch gdnm3', 2, 'smoke')
t = rep(t, 'GM2 SMOKE PASS', 'GM3 SMOKE PASS', 1, 'smoke')
t = rep(t, 'GM2 SMOKE FAIL', 'GM3 SMOKE FAIL', 1, 'smoke')
t = rep(t, 'GDNM_VARIANT=gdnm2 ', 'GDNM_VARIANT=gdnm3 ', 1, 'smoke')
t = rep(t, 'test_gdn_mem2.out', 'test_gdn_mem3.out', 3, 'smoke')
_st = stray(t, r'gm2|gdnm2|GM2|test_gdn_mem2')
assert not _st, 'smoke: stray GM-2 names outside comments: %r' % _st
out['smoke_gm3.sh'] = t

# ---- bench runner ----
s = open(R + 'run_gm2_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_gm2_bench.sh', 'run_gm3_bench.sh', 1, 'bench')
t = rep(t, 'GM-2', 'GM-3', 1, 'bench')
t = rep(t, 'probe_gm2_bench.out', 'probe_gm3_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_gm2.json', 'longrange_results_gm3.json', 3, 'bench')
assert not stray(t, r'gm2'), 'bench: stray GM-2 names'
out['run_gm3_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'gm2_supervise.sh', encoding='utf-8').read()
t = rep(s, 'gm2_supervise.sh', 'gm3_supervise.sh', 1, 'sup')
t = rep(t, 'GM-2', 'GM-3', 1, 'sup')
t = rep(t, 'gm2_status.txt', 'gm3_status.txt', 1, 'sup')
t = rep(t, 'gm2 chain DONE|gm2 chain FAILED', 'gm3 chain DONE|gm3 chain FAILED', 1, 'sup')
t = rep(t, 'bash chain_gm2.sh', 'bash chain_gm3.sh', 3, 'sup')
t = rep(t, 'gm2 supervisor:', 'gm3 supervisor:', 3, 'sup')
assert not stray(t, r'gm2'), 'sup: stray GM-2 names'
out['gm3_supervise.sh'] = t

# ---- driver ----
s = open(R + 'gm2_driver.ps1', encoding='utf-8').read()
t = rep(s, 'gm2_driver.ps1', 'gm3_driver.ps1', 1, 'drv')
t = rep(t, 'GM-2 chain (gm2 = GM-1 with the MEM readout normalised the way OpenASH does, with the same',
        'GM-3 chain (gm3 = GM-2 with the identity lanes forced to half of the MEM key energy, with the same', 1, 'drv')
t = rep(t, 'gm2_supervise.sh', 'gm3_supervise.sh', 1, 'drv')
t = rep(t, 'gm2 chain DONE|gm2 chain FAILED', 'gm3 chain DONE|gm3 chain FAILED', 1, 'drv')
t = rep(t, 'gm2_status.txt', 'gm3_status.txt', 1, 'drv')
t = rep(t, 'verdict_gm2.out', 'verdict_gm3.out', 1, 'drv')
t = rep(t, '=== gm2 status (tail) ===', '=== gm3 status (tail) ===', 1, 'drv')
assert not stray(t, r'gm2'), 'drv: stray GM-2 names'
out['gm3_driver.ps1'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
