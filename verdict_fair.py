# -*- coding: utf-8 -*-
"""verdict_fair.py — FAIR-1（公平配方对局：OpenASH 一侧对官方 FLA GDN，同 bs32、同数据顺序、同 160k 步 = 4 epochs）的预注册判读执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：FAIR-1」，2026-12-08 发射前），本脚本只做机械执行。
输入：
  - 两条臂的 train_log.json：训练期每 8000 步在 384 / 1024 / 2048 三个长度上的验证损失（--eval_lengths 1024,2048）
  - 官方四探针 bench（v35_release/results/longrange_results_fair1.json）与 L=2048 逐位置探针（pos2048_fair1.json）
OpenASH 一侧的架构由环境变量 FAIR_CONTESTANT 给出（默认 v53dy）；被 40k 守门终止按「未通过」记。
参照行（只记录）：dmk@160k（7 层旧旗舰，同配方）、GDN@320k（bs16 旧配方，同 1.966B token）、GDN@160k（bs16 旧配方，一半 token）。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
C_ARCH = os.environ.get('FAIR_CONTESTANT', 'v53dy')
K = 'full_gdn_bs32_160k'
N = 'full_%s_160k' % C_ARCH
K2, G32, G16 = 'full_v53dmk_160k', 'full_gdn_320k', 'full_gdn_160k'
ROOT = os.environ.get('FAIR_ROOT', '/mnt/e/OpenASH_loom')          # FAIR_ROOT 只为干跑测试（verdict_fair 的空跑）而设
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
LAST = [112000, 120000, 128000, 136000, 144000, 152000, 160000]      # 判据用的最后验证点（不足七个时取最后四个）
RES = os.environ.get('FAIR_RESULTS', 'v35_release/results/longrange_results_fair1.json')
POS = os.environ.get('FAIR_POS2048', 'v35_release/results/pos2048_fair1.json')
LINE_LM, LINE_FAR, LINE_REC_MEAN, LINE_REC_WINS = 0.02, 0.02, 0.10, 4
LABEL = {N: '%s@160k' % C_ARCH, K: 'GDN 公平配方', K2: 'dmk@160k', G32: 'GDN@320k(bs16)', G16: 'GDN@160k(bs16)'}
killed = os.path.exists('%s/%s/KILLED_40k' % (ROOT, N))


def train_log(key):
    p = '%s/%s/train_log.json' % (ROOT, key)
    if not os.path.exists(p):
        return None, None
    j = json.load(open(p, encoding='utf-8'))
    curve = {}
    for r in j['log']:
        if 'val_loss' in r:
            curve[int(r['step'])] = {384: float(r['val_loss'])}
            for l_ in (1024, 2048):
                if 'val_loss_L%d' % l_ in r:
                    curve[int(r['step'])][l_] = float(r['val_loss_L%d' % l_])
    return curve, j['log'][-1].get('ms_per_step')


print('OpenASH 一侧：%s（%s）| GDN 一侧：%s' % (LABEL[N], C_ARCH, LABEL[K]))
print('结果文件: %s | %s' % (RES, POS))
ck, ms_k = train_log(K)
cn, ms_n = train_log(N)
if killed or ck is None or cn is None or not os.path.exists(RES) or not os.path.exists(POS):
    verdict = '未通过（被 40k 守门终止）' if killed else '未通过（无结果）'
    print('%s：%s' % (LABEL[N], verdict))
else:
    steps = sorted(set(ck) & set(cn))
    cand = [s for s in LAST if s in steps]
    last = cand if len(cand) >= 4 else [s for s in steps][-4:]          # 判据用的验证点：正常是最后七个；不足四个时取最后四个共同点
    last = [s for s in last if all(L in cn[s] and L in ck[s] for L in (384, 1024, 2048))]
    if len(last) < 4:
        # 干跑（dryrun_verdict_fair.py）抓到的：共同验证点不足时会直接除零崩溃。这里改成明确拒绝判读。
        print('判据需要的验证点不够：最后窗口里两条臂在 384 / 1024 / 2048 三个长度上都有数据的点只有 %d 个（需 ≥ 4）——拒绝判读' % len(last))
        print()
        print('VERDICT: 未通过（验证点不足）')
        sys.exit(1)
    R = json.load(open(RES, encoding='utf-8'))
    P = json.load(open(POS, encoding='utf-8'))
    GAPS = sorted(int(g) for g in R['B_recall'])
    assert K in R['A_len_ppl'] and all(K in R['B_recall'][str(g)] for g in GAPS), 'comparator row missing - refuse to pass a verdict'
    print()
    print('=== 0. 训练期验证 ppl（每 8000 步；三个长度；括号内为 %s 对 GDN 的相对变化，负 = 更好）===' % LABEL[N])
    print('  三个长度两臂都有的验证点：%d 个（%d … %d）；判据用最后 %d 个：%s' % (
        len(steps), steps[0], steps[-1], len(last), ', '.join(str(s // 1000) + 'k' for s in last)))
    print('%7s | %16s | %16s | %16s' % ('step', 'L=384', 'L=1024', 'L=2048'))
    for s in steps:
        cells = []
        for L in (384, 1024, 2048):
            if L in cn[s] and L in ck[s]:
                cells.append('%8.3f(%+5.1f%%)' % (math.exp(cn[s][L]), (math.exp(cn[s][L] - ck[s][L]) - 1) * 100))
            else:
                cells.append('%14s' % '-')
        print('%7d | %s | %s | %s' % (s, cells[0], cells[1], cells[2]))
    print('  参照：两臂各自的累计 ms/步（含验证开销）%s %.0f | GDN %.0f' % (LABEL[N], ms_n or 0, ms_k or 0))
    # 判据 1 / 2：验证损失之差（对数域）在最后几个验证点上的均值，换算成 ppl 的相对变化
    m = {L: sum(cn[s][L] - ck[s][L] for s in last) / len(last) for L in (384, 1024, 2048) if all(L in cn[s] and L in ck[s] for s in last)}
    r1 = math.exp(m[384]) - 1
    far = max(math.exp(m[L]) - 1 - r1 for L in (1024, 2048) if L in m)
    print()
    print('=== 1. 官方 bench（末点，ppl）===')
    ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (N, K, K2, G32, G16) if k in R['A_len_ppl']}
    print('%6s %16s %16s %10s %14s %14s' % ('L', LABEL[N], LABEL[K], 'dmk@160k', 'GDN@320k(bs16)', 'GDN@160k(bs16)'))
    for i, L in enumerate(LENGTHS):
        row = '%6d' % L
        for k in (N, K, K2, G32, G16):
            row += ' %16s' % (('%.2f' % ppl[k][i]) if k in ppl else '-')
        print(row)
    if N in ppl and K in ppl:
        print('%s 对 GDN 公平配方：' % LABEL[N] + ' | '.join('@%d %+.1f%%' % (L, (ppl[N][i] / ppl[K][i] - 1) * 100) for i, L in enumerate(LENGTHS)))
        if G32 in ppl:
            print('%s 对 GDN@320k（bs16 旧配方，同 token）：' % LABEL[N] + ' | '.join('@%d %+.1f%%' % (L, (ppl[N][i] / ppl[G32][i] - 1) * 100) for i, L in enumerate(LENGTHS)))
            print('GDN 公平配方 对 GDN@320k（bs16 旧配方）：' + ' | '.join('@%d %+.1f%%' % (L, (ppl[K][i] / ppl[G32][i] - 1) * 100) for i, L in enumerate(LENGTHS)))
    print()
    print('=== 2. L=2048 逐位置 ppl（留出切片，不重叠窗口）===')
    for k in (N, K):
        if k in P:
            print('  %-16s 整体 %.3f | 位置 0–383 %.3f | 位置 1024–2047 %.3f' % (LABEL[k], P[k]['overall'], P[k]['near'], P[k]['far']))
    if N in P and K in P:
        bn, bk = P[N]['buckets'], P[K]['buckets']
        print('  %s 更低的桶：远端（768–2047）%d/10；近端（0–383）%d/3' % (
            LABEL[N], sum(1 for i in range(6, 16) if bn[i] < bk[i]), sum(1 for i in range(0, 3) if bn[i] < bk[i])))
    print()
    print('=== 3. 召回 gain（fresh − repeat CE，越高越好）===')
    RB = R['B_recall']
    gn = {g: RB[str(g)][N][2] for g in GAPS}
    gk = {g: RB[str(g)][K][2] for g in GAPS}
    print('%5s | %16s %16s | %8s' % ('gap', LABEL[N], LABEL[K], '差'))
    for g in GAPS:
        print('%5d | %16.2f %16.2f | %+8.2f' % (g, gn[g], gk[g], gn[g] - gk[g]))
    dmean = sum(gn[g] - gk[g] for g in GAPS) / len(GAPS)
    wins = sum(1 for g in GAPS if gn[g] - gk[g] > 0)
    dmin = min(gn[g] - gk[g] for g in GAPS)
    print()
    print('=== 预注册判读（机械执行）===')
    c1 = r1 <= LINE_LM
    c2 = far <= LINE_FAR
    c3 = dmean >= LINE_REC_MEAN and wins >= LINE_REC_WINS
    print('判据 1 LM 不劣（L=384，最后 %d 个验证点均值 %s）：ppl 相对差 %+.2f%%（需 ≤ +2.00%%）→ %s' % (
        len(last), '/'.join(str(s // 1000) + 'k' for s in last), r1 * 100, '成立' if c1 else '不成立'))
    print('判据 2 长度不劣（远端对近端差分，同样取最后 %d 个验证点的均值）：max(@1024, @2048) − @384 = %+.2f%%（需 ≤ +2.00%%；@1024 %+.2f%%，@2048 %+.2f%%）→ %s' % (
        len(last), far * 100, (math.exp(m[1024]) - 1) * 100 if 1024 in m else float('nan'),
        (math.exp(m[2048]) - 1) * 100 if 2048 in m else float('nan'), '成立' if c2 else '不成立'))
    print('判据 3 召回领先：五个 gap 的 gain 差均值 %+.3f（需 ≥ +0.10）| 领先的 gap %d/5（需 ≥ 4）| 最差 %+.3f → %s' % (
        dmean, wins, dmin, '成立' if c3 else '不成立'))
    if c1 and c2 and c3:
        verdict = '超越成立：召回领先，LM 与长长度不劣'
    elif not c3:
        verdict = '未通过：召回没有领先'
    elif not c1:
        verdict = '未通过：LM 落后超过线'
    else:
        verdict = '权衡点：训练长度内不劣，长长度落后'
print()
print('VERDICT: ' + verdict)
