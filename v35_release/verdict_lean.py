# -*- coding: utf-8 -*-
"""verdict_lean.py — LEAN-1（精简版 dx@80k 对 dmn@80k，同 span 同种子，各 80k 步 = 2 epochs）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：LEAN-1」，2026-12-08 发射前），本脚本只做机械执行。
输入：
  - 两条 run 的 train_log.json（E:\\OpenASH_loom\\<key>\\train_log.json）：训练期每 8000 步的验证损失
  - 官方四探针 bench（v35_release/results/longrange_results_lean_dx.json）
  - L=2048 逐位置探针（v35_release/results/pos2048_lean_dx.json）
被 40k 守门终止按「未通过（被 40k 守门终止）」记。GDN@160k（同 983M token，bs16）与 dmk@80k 只作参照记录。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
N, K, K3, G = 'full_v53dx_80k', 'full_v53dmn_80k', 'full_v53dmk_80k_g3', 'full_gdn_160k'
NAME = {N: 'dx@80k', K: 'dmn@80k', K3: 'dmk@80k', G: 'GDN@160k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
LAST = [56000, 64000, 72000, 80000]          # 判据 1 用的四个验证点
RES = os.environ.get('LEAN_RESULTS', 'v35_release/results/longrange_results_lean_dx.json')
POS = os.environ.get('LEAN_POS2048', 'v35_release/results/pos2048_lean_dx.json')
ROOT = '/mnt/e/OpenASH_loom'
LINE_LM, LINE_FAR, LINE_REC_MEAN, LINE_REC_MIN = 0.02, 0.02, -0.10, -0.20
killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, N))


def train_log(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    if not os.path.exists(p):
        return None, None
    j = json.load(open(p, encoding='utf-8'))
    curve = [(int(r['step']), float(r['val_loss'])) for r in j['log'] if 'val_loss' in r]
    return curve, j['log'][-1].get('ms_per_step')


print('结果文件: %s | %s' % (RES, POS))
cn, ms_n = train_log(N)
ck, ms_k = train_log(K)
if killed or cn is None or not os.path.exists(RES) or not os.path.exists(POS):
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
    print('%s：%s' % (NAME[N], verdict))
else:
    dn = dict(cn)
    dk = dict(ck)
    mn = sum(dn[s] for s in LAST) / len(LAST)
    mk = sum(dk[s] for s in LAST) / len(LAST)
    r1 = math.exp(mn - mk) - 1
    R = json.load(open(RES, encoding='utf-8'))
    P = json.load(open(POS, encoding='utf-8'))
    GAPS = sorted(int(g) for g in R['B_recall'])
    assert K in R['A_len_ppl'] and all(K in R['B_recall'][str(g)] for g in GAPS), 'comparator row missing - refuse to pass a verdict'
    ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (N, K, K3, G) if k in R['A_len_ppl']}
    RB = R['B_recall']
    gn = {g: RB[str(g)][N][2] for g in GAPS}
    gk = {g: RB[str(g)][K][2] for g in GAPS}
    gg = {g: RB[str(g)][G][2] for g in GAPS}
    r = {L: ppl[N][i] / ppl[K][i] - 1 for i, L in enumerate(LENGTHS)}
    rg = {L: ppl[N][i] / ppl[G][i] - 1 for i, L in enumerate(LENGTHS)}
    print()
    print('=== 0. 训练期验证（每 8000 步；val ppl；括号内为 dx 对 dmn@80k 的相对变化，负 = 更好）===')
    print('%7s %14s %14s %12s' % ('step', 'dx@80k', 'dmn@80k', 'dx−dmn'))
    for s in sorted(set(dn) | set(dk)):
        if s in dn and s in dk:
            pn, pk = math.exp(dn[s]), math.exp(dk[s])
            print('%7d %14.3f %14.3f %+11.2f%%' % (s, pn, pk, (pn / pk - 1) * 100))
        else:
            print('%7d %14s %14s' % (s, ('%.3f' % math.exp(dn[s])) if s in dn else '-', ('%.3f' % math.exp(dk[s])) if s in dk else '-'))
    print('最后四个验证点（%s）的均值：dx %.3f | dmn %.3f（%+.2f%%）' % (
        '/'.join(str(s // 1000) + 'k' for s in LAST), math.exp(mn), math.exp(mk), r1 * 100))
    print('累计 ms/步（含验证开销）：dx %s | dmn %s' % (
        ('%.0f' % ms_n) if ms_n else '-', ('%.0f' % ms_k) if ms_k else '-'))
    print()
    print('=== 1. LM（官方 bench，ppl）===')
    print('%6s %16s %16s %10s %10s' % ('L', 'dx@80k', 'dmn@80k', 'dmk@80k', 'GDN@160k'))
    for i, L in enumerate(LENGTHS):
        print('%6d %10.2f(%+5.1f%%) %10.2f %10.2f %10.2f' % (L, ppl[N][i], r[L] * 100, ppl[K][i], ppl[K3][i], ppl[G][i]))
    print('dx 对 GDN@160k：' + ' | '.join('@%d %+.1f%%' % (L, rg[L] * 100) for L in LENGTHS))
    far = max(r[1024], r[2048]) - r[384]
    print()
    print('=== 2. L=2048 逐位置 ppl（留出切片，不重叠窗口）===')
    print('整体：dx %.3f | dmn %.3f（%+.2f%%）' % (P[N]['overall'], P[K]['overall'], (P[N]['overall'] / P[K]['overall'] - 1) * 100))
    print('位置 0–383：dx %.3f | dmn %.3f（%+.2f%%）' % (P[N]['near'], P[K]['near'], (P[N]['near'] / P[K]['near'] - 1) * 100))
    print('位置 1024–2047：dx %.3f | dmn %.3f（%+.2f%%）' % (P[N]['far'], P[K]['far'], (P[N]['far'] / P[K]['far'] - 1) * 100))
    bn, bk = P[N]['buckets'], P[K]['buckets']
    print('逐桶 CE（每 128 个位置；dx 更低的桶用 * 标出）：')
    print('  位置 ' + ' '.join('%7d' % (i * 128) for i in range(16)))
    print('  dx    ' + ' '.join('%7.3f' % b for b in bn))
    print('  dmn   ' + ' '.join('%7.3f' % b for b in bk))
    print('        ' + ' '.join('      *' if bn[i] < bk[i] else '       ' for i in range(16)))
    print('远端桶（768–2047）dx 更低：%d/10；近端桶（0–383）dx 更低：%d/3' % (
        sum(1 for i in range(6, 16) if bn[i] < bk[i]), sum(1 for i in range(0, 3) if bn[i] < bk[i])))
    print()
    print('=== 3. 召回 gain（fresh − repeat CE，越高越好）===')
    print('%5s | %6s %6s %6s | %8s %8s' % ('gap', 'dx', 'dmn', 'GDN', 'dx−dmn', 'dx−GDN'))
    for g in GAPS:
        print('%5d | %6.2f %6.2f %6.2f | %+8.2f %+8.2f' % (g, gn[g], gk[g], gg[g], gn[g] - gk[g], gn[g] - gg[g]))
    dmean = sum(gn[g] - gk[g] for g in GAPS) / len(GAPS)
    dmin = min(gn[g] - gk[g] for g in GAPS)
    print()
    print('=== 预注册判读（机械执行）===')
    c1 = r1 <= LINE_LM
    c2 = far <= LINE_FAR
    c3 = dmean >= LINE_REC_MEAN and dmin > LINE_REC_MIN
    print('判据 1 LM 不劣（最后四个验证点均值）：dx 对 dmn %+.2f%%（需 ≤ +2.00%%）→ %s' % (r1 * 100, '成立' if c1 else '不成立'))
    print('判据 2 长度不劣（远端对近端差分）：max(@1024, @2048) − @384 = %+.2f%%（需 ≤ +2.00%%；@1024 %+.2f%%，@2048 %+.2f%%，@384 %+.2f%%）→ %s' % (
        far * 100, r[1024] * 100, r[2048] * 100, r[384] * 100, '成立' if c2 else '不成立'))
    print('判据 3 召回不塌：五个 gap 的 gain 差均值 %+.3f（需 ≥ −0.10）| 最差 %+.3f（需 > −0.20）→ %s' % (
        dmean, dmin, '成立' if c3 else '不成立'))
    if c1 and c2 and c3:
        verdict = '成立：精简版更快，且不付 LM、长长度、召回代价'
    elif not c1:
        verdict = '未通过：LM 代价超过线（① 通道或换掉的几何是 LM 支柱）'
    elif not c2:
        verdict = '权衡点：训练长度内不劣，长长度受损'
    else:
        verdict = '未通过：召回受损'
print()
print('VERDICT: ' + verdict)
