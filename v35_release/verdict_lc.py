# -*- coding: utf-8 -*-
"""verdict_lc.py — LC-1 长序列续训的预注册判读执行器。

判据先于结果成文（REPORT_v35.md「预注册：LC-1 长序列续训」，2026-12-06 发射前），本脚本只做机械执行。
被检验者：dmk@160k + 1 亿 token 的窗长 2048 续训（full_v53dmk_160k_lc100m）。
对手：GDN@320k + 完全相同的续训（full_gdn_320k_lc100m）。父模型（full_v53dmk_160k、full_gdn_320k）同场重测，作短端代价的基准。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
C, G, P, PG = 'full_v53dmk_160k_lc100m', 'full_gdn_320k_lc100m', 'full_v53dmk_160k', 'full_gdn_320k'
NAME = {C: 'dmk+LC', G: 'GDN+LC', P: 'dmk@160k', PG: 'GDN@320k'}
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
SHORT = range(4)                      # 64 / 128 / 256 / 384
RES = os.environ.get('LC_RESULTS', 'v35_release/results/longrange_results_lc.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
missing = [k for k in (C, G, P, PG) if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks keys %s - refuse to pass a verdict' % (RES, missing))
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (C, G, P, PG)}
GAPS = sorted(int(g) for g in R['B_recall'])
gain = {k: {g: R['B_recall'][str(g)][k][2] for g in GAPS} for k in (C, G, P, PG)}
print('结果文件: %s' % RES)

print()
print('=== LM（困惑度，越低越好）===')
print('%6s %9s %9s %9s %9s | %9s %9s %10s' % ('L', 'dmk+LC', 'GDN+LC', 'dmk@160k', 'GDN@320k', '对父模型', 'GDN对父', '对 GDN+LC'))
for i, L in enumerate(LENGTHS):
    print('%6d %9.2f %9.2f %9.2f %9.2f | %+8.2f%% %+8.2f%% %+9.2f%%' % (
        L, ppl[C][i], ppl[G][i], ppl[P][i], ppl[PG][i],
        (ppl[C][i] / ppl[P][i] - 1) * 100, (ppl[G][i] / ppl[PG][i] - 1) * 100, (ppl[C][i] / ppl[G][i] - 1) * 100))

print()
print('=== 召回 gain（fresh − repeat CE，越高越好）===')
print('%5s | %7s %7s %9s %9s | %10s' % ('gap', 'dmk+LC', 'GDN+LC', 'dmk@160k', 'GDN@320k', 'dmk+LC−GDN+LC'))
for g in GAPS:
    print('%5d | %7.2f %7.2f %9.2f %9.2f | %+10.2f' % (g, gain[C][g], gain[G][g], gain[P][g], gain[PG][g], gain[C][g] - gain[G][g]))

print()
print('=== 利用曲线（L=384，8 桶，loss）===')
for k in (C, G, P):
    print('   %-9s: %s' % (NAME[k], ' '.join('%5.2f' % x for x in R['C_pos'][k])))

print()
print('=== 预注册判读（机械执行）===')
c1a = ppl[C][6] <= 0.98 * ppl[G][6]
c1b = ppl[C][5] <= ppl[G][5]
c1 = c1a and c1b
c2_bad = [(LENGTHS[i], (ppl[C][i] / ppl[P][i] - 1) * 100) for i in SHORT if ppl[C][i] > 1.015 * ppl[P][i]]
c2 = not c2_bad
n_rec = sum(1 for g in GAPS if gain[C][g] >= gain[G][g])
c3 = n_rec >= 4
print('1. 长端（主判据）：@2048 %.2f 对 GDN+LC %.2f（需 ≤ 其 98%% = %.3f）→ %s；@1024 %.2f 对 %.2f（需不差于）→ %s → %s' % (
    ppl[C][6], ppl[G][6], 0.98 * ppl[G][6], '过' if c1a else '未过', ppl[C][5], ppl[G][5], '过' if c1b else '未过', '过' if c1 else '未过'))
print('2. 短端代价：64–384 各不比 dmk@160k 差过 1.5%% → 超出的长度: %s → %s' % (c2_bad if c2_bad else '无', '过' if c2 else '未过'))
print('3. 召回：不低于 GDN+LC 的 gap 数 %d/%d（需 ≥ 4）→ %s' % (n_rec, len(GAPS), '过' if c3 else '未过'))
verdict = '通过：续训版取代 dmk@160k 成为预训练旗舰' if (c1 and c2 and c3) else '未通过：续训版不采用，旗舰仍为 dmk@160k'
print('dmk+LC → %s' % verdict)
print()
print('注（预注册已写明）：主判据的 2%% 门槛是为盖过单次训练约 1%% 的噪声；通过也只是单种子证据，验收链与第二种子另行安排。')
print()
print('=== 训练期验证（窗长 2048，每 2000 步）===')
try:
    for k, p in ((C, '/mnt/e/OpenASH_loom/full_v53dmk_160k_lc100m/train_log.json'),
                 (G, '/mnt/e/OpenASH_loom/full_gdn_320k_lc100m/train_log.json')):
        lg = json.load(open(p, encoding='utf-8'))['log']
        v0 = json.load(open(p, encoding='utf-8')).get('val_at_init')
        pts = ' / '.join('%d:%.2f' % (r['step'], math.exp(r['val_loss'])) for r in lg if 'val_loss' in r)
        print('   %-9s: 起点 %s | %s' % (NAME[k], ('%.2f' % math.exp(v0)) if v0 is not None else '-', pts))
except Exception as e:
    print('   （训练日志读取失败：%s）' % repr(e)[:120])
print()
print('VERDICT: ' + verdict)
