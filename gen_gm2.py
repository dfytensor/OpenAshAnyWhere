# -*- coding: utf-8 -*-
"""gen_gm2.py — 一次性生成器（跑一次）：由 GM-1 的链脚本生成 GM-2（gm2 = gm + MEM 读出按 OpenASH 口径归一化）的链脚本。
   每处替换都核对出现次数，对不上就中止、不写任何文件。GM-1 的脚本原样保留（已归档）。"""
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
s = open(R + 'chain_gm.sh', encoding='utf-8').read()
body = s[s.index('cd /mnt/f/OpenASH2605'):]
header = ('#!/bin/bash\n'
          '# chain_gm2.sh — GM-2：gm2（arch gdnm2）= gm（官方 FLA GDN 的主干 + OpenASH 的 MEM 头旁路）再加一处改动：\n'
          '#   MEM 读出按 OpenASH 的 _kv_out 口径归一化（逐 token、逐 lane 在头维上 RMS，乘初值为 1 的门）后再进残差。\n'
          '#   对 GDN 公平配方那一臂（FAIR-1 的 A 臂）的配对对局：协议逐项相同（bs32、span 种子 23、160k 步、同数据顺序、\n'
          '#   同学习率调度、每 8000 步在 384 / 1024 / 2048 三个长度上验证）。\n'
          '#   → 官方四探针 bench（含 gm@160k 作参照）→ L=2048 逐位置探针 → 判读（verdict_fair.py 以 FAIR_CONTESTANT=gdnm2 运行）。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：GM-2」。发射条件：放行标记 E:\\OpenASH_loom\\GM2_GO（预注册提交后才放）。\n'
          '#   阶段 0 在空闲 GPU 上跑冒烟（smoke_gm2.sh 自己写 smoke_gm2.out），失败则不发射。40k 守门线同 GM-1（GDN 同步数 × 1.05）。\n'
          '#   由 gen_gm2.py 从 chain_gm.sh 生成。\n')
t = rep(body, 'gm_status.txt', 'gm2_status.txt', 1, 'chain')
t = rep(t, 'GM_GO', 'GM2_GO', 1, 'chain')
t = re.sub(r'\bgm\b', 'gm2', t)
t = rep(t, 'train_arm gm2 gdnm full_gdnm_160k', 'train_arm gm2 gdnm2 full_gdnm_160k', 1, 'chain')
t = rep(t, 'FAIR_CONTESTANT=gdnm ', 'FAIR_CONTESTANT=gdnm2 ', 1, 'chain')
t = rep(t, 'BENCH_KEYS="full_gdnm_160k,full_gdn_bs32_160k,', 'BENCH_KEYS="full_gdnm2_160k,full_gdn_bs32_160k,full_gdnm_160k,', 1, 'chain')
t = rep(t, 'train_arm gm2 gdnm2 full_gdnm_160k', 'train_arm gm2 gdnm2 full_gdnm2_160k', 1, 'chain')
t = rep(t, 'smoke_gm.out', 'smoke_gm2.out', 3, 'chain')
t = rep(t, 'smoke_gm.run', 'smoke_gm2.run', 1, 'chain')
t = rep(t, 'smoke_gm.sh', 'smoke_gm2.sh', 1, 'chain')
t = rep(t, 'GM SMOKE PASS', 'GM2 SMOKE PASS', 1, 'chain')
t = rep(t, 'probe_gm_bench', 'probe_gm2_bench', 2, 'chain')
t = rep(t, 'run_gm_bench.sh', 'run_gm2_bench.sh', 1, 'chain')
t = rep(t, 'pos2048_gm1.json', 'pos2048_gm2.json', 2, 'chain')
t = rep(t, 'longrange_results_gm1.json', 'longrange_results_gm2.json', 1, 'chain')
t = rep(t, 'verdict_gm.out', 'verdict_gm2.out', 2, 'chain')
_stray = [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines()
          if re.search(r'gm1|smoke_gm\.|\bgm\b|gdnm[^2]|GM_GO', ln.replace('full_gdnm_160k,', ''))]   # bench 里的 gm@160k 参照键是唯一允许的
assert not _stray, 'chain: stray GM-1 names outside comments: %r' % _stray
out['chain_gm2.sh'] = header + t

# ---- smoke ----
s = open(R + 'smoke_gm.sh', encoding='utf-8').read()
t = rep(s, 'smoke_gm.out', 'smoke_gm2.out', 2, 'smoke')
t = rep(t, 'smoke_gm_train.out', 'smoke_gm2_train.out', 6, 'smoke')
t = rep(t, '_smoke_gm', '_smoke_gm2', 1, 'smoke')
t = rep(t, '--arch gdnm', '--arch gdnm2', 2, 'smoke')
t = rep(t, 'GM SMOKE PASS', 'GM2 SMOKE PASS', 1, 'smoke')
t = rep(t, 'GM SMOKE FAIL', 'GM2 SMOKE FAIL', 1, 'smoke')
t = rep(t, 'wsl_venv/bin/python -u test_gdn_mem.py > test_gdn_mem.out 2>&1',
        'GDNM_VARIANT=gdnm2 wsl_venv/bin/python -u test_gdn_mem.py > test_gdn_mem2.out 2>&1', 1, 'smoke')
t = rep(t, 'test_gdn_mem.out', 'test_gdn_mem2.out', 2, 'smoke')
# 生成后自查：除注释外不得残留 GM-1 的名字（第一版生成器把每一步替换都作用在原文上，只有最后两处生效——是对生成文件的检查抓到的）
_stray = [ln.strip()[:120] for ln in re.sub(r'#.*', '', t).splitlines()
          if re.search(r'smoke_gm\.|smoke_gm_train|_smoke_gm\b|gdnm[^2]|GM SMOKE|test_gdn_mem\.out', ln)]
assert not _stray, 'smoke: stray GM-1 names outside comments: %r' % _stray
out['smoke_gm2.sh'] = t

# ---- bench runner ----
s = open(R + 'run_gm_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_gm_bench.sh', 'run_gm2_bench.sh', 1, 'bench')
t = rep(t, 'GM-1', 'GM-2', 1, 'bench')
t = rep(t, 'probe_gm_bench.out', 'probe_gm2_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_gm1.json', 'longrange_results_gm2.json', 3, 'bench')
out['run_gm2_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'gm_supervise.sh', encoding='utf-8').read()
t = rep(s, 'gm_supervise.sh', 'gm2_supervise.sh', 1, 'sup')
t = rep(t, 'GM-1', 'GM-2', 1, 'sup')
t = rep(t, 'gm_status.txt', 'gm2_status.txt', 1, 'sup')
t = rep(t, 'gm chain DONE|gm chain FAILED', 'gm2 chain DONE|gm2 chain FAILED', 1, 'sup')
t = rep(t, 'bash chain_gm.sh', 'bash chain_gm2.sh', 3, 'sup')
t = rep(t, 'gm supervisor:', 'gm2 supervisor:', 3, 'sup')
out['gm2_supervise.sh'] = t

# ---- driver ----
s = open(R + 'gm_driver.ps1', encoding='utf-8').read()
t = rep(s, 'gm_driver.ps1', 'gm2_driver.ps1', 1, 'drv')
t = rep(t, 'GM-1 chain (gm = the official FLA GDN backbone plus the OpenASH MEM-head bypass, with the same',
        'GM-2 chain (gm2 = GM-1 with the MEM readout normalised the way OpenASH does, with the same', 1, 'drv')
t = rep(t, 'gm_supervise.sh', 'gm2_supervise.sh', 1, 'drv')
t = rep(t, 'gm chain DONE|gm chain FAILED', 'gm2 chain DONE|gm2 chain FAILED', 1, 'drv')
t = rep(t, 'gm_status.txt', 'gm2_status.txt', 1, 'drv')
t = rep(t, 'verdict_gm.out', 'verdict_gm2.out', 1, 'drv')
t = rep(t, '=== gm status (tail) ===', '=== gm2 status (tail) ===', 1, 'drv')
out['gm2_driver.ps1'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
