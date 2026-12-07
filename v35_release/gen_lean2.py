# -*- coding: utf-8 -*-
"""gen_lean2.py — 一次性生成器（跑一次）：由 LEAN-1 的链脚本生成 LEAN-2（dy = dx + 满秩词嵌入）的链脚本。
   每处替换都核对出现次数，对不上就中止、不写任何文件。LEAN-1 的脚本原样保留（已归档）。"""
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
s = open(R + 'chain_lean.sh', encoding='utf-8').read()
head_end = s.index('cd /mnt/f/OpenASH2605')
header = ('#!/bin/bash\n'
          '# chain_lean2.sh — LEAN-2：dy@80k（dx + 满秩词嵌入：把秩 192 的因子化词嵌入换回 768 维，FFN 相应缩小保持等规模）\n'
          '#   对 dmn@80k 的配对筛选（80k 步 = 2 epochs，同 span 同种子），dx@80k 作第二参照 → 官方四探针 bench → L=2048 逐位置探针 → 判读。\n'
          '#   预注册见 REPORT_v35.md「📐 预注册：LEAN-2」。发射条件：放行标记 E:\\OpenASH_loom\\LEAN2_GO（预注册提交后才放）。\n'
          '#   数值路径：六个加速开关全开 + 融合 AdamW。阶段 0 在空闲 GPU 上重跑冒烟（smoke_lean.py 以环境变量换成 dy），失败则不发射。\n'
          '#   之后与 chain_lean.sh 相同：续训存档每 4000 步、崩溃自动续训（≤8 次）、两段式看门狗；40k 守门（只杀不捧）：\n'
          '#   第 40000 步的验证 ppl 超过 dmn@80k 同步数的 +10% 即终止。由 gen_lean2.py 从 chain_lean.sh 生成。\n')
s = header + s[head_end:]
t = re.sub(r'\blean\b', 'lean2', s)
t = rep(t, 'lean_status.txt', 'lean2_status.txt', 1, 'chain')
t = rep(t, 'LEAN_GO', 'LEAN2_GO', 1, 'chain')
t = rep(t, 'smoke_lean.out', 'smoke_lean2.out', 4, 'chain')
t = rep(t, 'wsl_venv/bin/python -u smoke_lean.py fused',
        'env LEAN_ARCH=v53dy LEAN_EXPECTED_PARAMS=105494237 LEAN_EXPECTED_EM=full wsl_venv/bin/python -u smoke_lean.py fused', 1, 'chain')   # run_stage 用 "$@" 启动：赋值前缀经展开不是赋值，必须走 env
t = rep(t, 'run_lean_bench.sh', 'run_lean2_bench.sh', 1, 'chain')
t = rep(t, 'probe_lean_bench', 'probe_lean2_bench', 2, 'chain')
t = rep(t, 'pos2048_lean_dx.json', 'pos2048_lean_dy.json', 1, 'chain')
t = rep(t, 'verdict_lean', 'verdict_lean2', 3, 'chain')
t = rep(t, 'BENCH_KEYS="full_v53dx_80k,full_v53dmn_80k,full_v53dmk_80k_g3,full_gdn_160k"',
        'BENCH_KEYS="full_v53dy_80k,full_v53dx_80k,full_v53dmn_80k,full_gdn_160k"', 1, 'chain')
t = rep(t, 'train_arm dx v53dx full_v53dx_80k "$LINE"', 'train_arm dy v53dy full_v53dy_80k "$LINE"', 1, 'chain')
t = rep(t, '# ---- A. 精简版 dx：从头训练 80k 步（守门线 = dmn@80k 第 40000 步的验证 ppl × 1.10）----',
        '# ---- A. dy（dx + 满秩词嵌入）：从头训练 80k 步（守门线 = dmn@80k 第 40000 步的验证 ppl × 1.10）----', 1, 'chain')
t = rep(t, '40k gate line for dx:', '40k gate line for dy:', 1, 'chain')
t = rep(t, 'lean2 dx result', 'lean2 dy result', 1, 'chain')
t = rep(t, 'fail A-dx', 'fail A-dy', 1, 'chain')
_stray = [ln.strip()[:160] for ln in re.sub(r'#.*', '', t).replace('full_v53dx_80k', '').splitlines() if 'dx' in ln]
assert not _stray, 'chain: stray dx outside comments: %r' % _stray      # bench 里的 dx@80k 参照键是唯一允许的
out['chain_lean2.sh'] = t

# ---- bench runner ----
s = open(R + 'run_lean_bench.sh', encoding='utf-8').read()
t = rep(s, 'run_lean_bench.sh', 'run_lean2_bench.sh', 1, 'bench')
t = rep(t, 'LEAN-1', 'LEAN-2', 1, 'bench')
t = rep(t, 'probe_lean_bench.out', 'probe_lean2_bench.out', 4, 'bench')
t = rep(t, 'longrange_results_lean_dx.json', 'longrange_results_lean_dy.json', 3, 'bench')
out['run_lean2_bench.sh'] = t

# ---- supervisor ----
s = open(R + 'lean_supervise.sh', encoding='utf-8').read()
t = rep(s, 'lean_supervise.sh', 'lean2_supervise.sh', 1, 'sup')
t = rep(t, 'LEAN-1', 'LEAN-2', 1, 'sup')
t = rep(t, 'lean_status.txt', 'lean2_status.txt', 1, 'sup')
t = rep(t, 'lean chain DONE|lean chain FAILED', 'lean2 chain DONE|lean2 chain FAILED', 1, 'sup')
t = rep(t, 'bash chain_lean.sh', 'bash chain_lean2.sh', 3, 'sup')
t = rep(t, 'lean supervisor:', 'lean2 supervisor:', 3, 'sup')
out['lean2_supervise.sh'] = t

# ---- driver ----
s = open(R + 'lean_driver.ps1', encoding='utf-8').read()
t = rep(s, 'lean_driver.ps1', 'lean2_driver.ps1', 1, 'drv')
t = rep(t, 'LEAN-1', 'LEAN-2', 1, 'drv')
t = rep(t, 'the lean variant dx at 80k steps vs the existing dmn@80k;', 'dy = dx with a full-rank input embedding, at 80k steps vs the existing dmn@80k and dx@80k;', 1, 'drv')
t = rep(t, 'lean_supervise.sh', 'lean2_supervise.sh', 1, 'drv')
t = rep(t, 'lean chain DONE|lean chain FAILED', 'lean2 chain DONE|lean2 chain FAILED', 1, 'drv')
t = rep(t, 'lean_status.txt', 'lean2_status.txt', 1, 'drv')
t = rep(t, 'verdict_lean.out', 'verdict_lean2.out', 1, 'drv')
t = rep(t, '=== lean status (tail) ===', '=== lean2 status (tail) ===', 1, 'drv')
out['lean2_driver.ps1'] = t

# ---- verdict ----
s = open(R + 'verdict_lean.py', encoding='utf-8').read()
t = re.sub(r'dx(?!@)', 'dy', s)                      # dx 的键、文件名与文字 → dy
t = re.sub(r'dx@80k', 'dy@80k', t)
t = rep(t, "'full_v53dmk_80k_g3'", "'full_v53dx_80k'", 1, 'verdict')
t = rep(t, "K3: 'dmk@80k'", "K3: 'dx@80k'", 1, 'verdict')
t = rep(t, "'dmn@80k', 'dmk@80k', 'GDN@160k'", "'dmn@80k', 'dx@80k', 'GDN@160k'", 1, 'verdict')
t = rep(t, 'verdict_lean.py —', 'verdict_lean2.py —', 1, 'verdict')
t = rep(t, 'LEAN-1', 'LEAN-2', 2, 'verdict')
t = rep(t, "'成立：精简版更快，且不付 LM、长长度、召回代价'", "'成立：dy 不劣于 dmn，且比 dx 更好（补回了 dx 的差距）'", 1, 'verdict')
t = rep(t, "'未通过：LM 代价超过线（① 通道或换掉的几何是 LM 支柱）'", "'未通过：LM 代价超过线'", 1, 'verdict')
# LEAN-2 增补的判据 4（方向性）：相对直接的父本 dx@80k，十个验证点均值的相对差 ≤ 0
_old_if = ("    if c1 and c2 and c3:\n"
           "        verdict = '成立：dy 不劣于 dmn，且比 dx 更好（补回了 dx 的差距）'\n"
           "    elif not c1:\n"
           "        verdict = '未通过：LM 代价超过线'\n")
_new_if = ("    cx, _ = train_log(K3)\n"
           "    r4 = float('nan')\n"
           "    if cx:\n"
           "        px = dict(cx)\n"
           "        common = [s for s in dn if s in px]\n"
           "        r4 = sum(math.exp(dn[s] - px[s]) - 1 for s in common) / len(common)\n"
           "        last = [s for s in LAST if s in px]\n"
           "        r4n = sum(math.exp(dn[s] - px[s]) - 1 for s in last) / len(last)\n"
           "        print('dy 对 dx@80k（直接父本）：十个验证点均值的相对差 %+.2f%%（%d 个点，dy 更低的点 %d 个）| 最后四点均值 %+.2f%%' % (\n"
           "            r4 * 100, len(common), sum(1 for s in common if dn[s] < px[s]), r4n * 100))\n"
           "    c4 = r4 <= 0.0\n"
           "    print('判据 4（方向性）相对 dx：十个验证点均值 %+.2f%%（需 ≤ 0）→ %s' % (r4 * 100, '成立' if c4 else '不成立'))\n"
           "    if c1 and c2 and c3 and c4:\n"
           "        verdict = '成立：dy 不劣于 dmn，且比 dx 更好（补回了 dx 的差距）'\n"
           "    elif not c1:\n"
           "        verdict = '未通过：LM 代价超过线'\n"
           "    elif c1 and c2 and c3:\n"
           "        verdict = '不劣但未补回：dy 不劣于 dmn，但相对 dx 没有可检出的改善'\n")
t = rep(t, _old_if, _new_if, 1, 'verdict-c4')
out['verdict_lean2.py'] = t

if fail:
    print('FAILED:')
    for f in fail:
        print('  ', f)
    sys.exit(1)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('wrote', k, len(v.splitlines()), 'lines')
