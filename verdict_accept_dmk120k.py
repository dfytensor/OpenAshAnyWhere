# -*- coding: utf-8 -*-
"""verdict_accept_dmk120k.py — ACCEPT-dmk120k（3 epoch 底座 dmk@120k 的验收链，配对 GDN@320k 的既有链结果）的预注册判读执行器
判据先于结果成文（REPORT_v35.md「📐 预注册：ACCEPT-dmk120k」，2026-12-04 发射前），本脚本只做机械执行。
主判据是"底座检验"：SFT 终点验证 loss < 1.0370（dmk@160k 底座的值）——这是对"3 epoch 底座下游也更好"的一次未被看过的检验。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = r'F:\OpenASH2605'
REF_SFT_LOSS = {'dmk@160k': 1.0370, 'dms@160k': 1.0481, 'GDN@320k': 0.9775}     # 既有链的 SFT 终点验证 loss
REF_CHAIN = {'dmk@160k': {'pre': 23.12, 'sft': 22.72, 'grpo': 26.24, 'grpo_c': 27.36},
             'dms@160k': {'pre': 24.48, 'sft': 24.40, 'grpo': 27.60, 'grpo_c': 26.80}}
STAGES = [('pre', '预训', 'full_v53dmk_120k', 'full_gdn_320k'),
          ('sft', '+SFT', 'sft_dmk120k', 'sft_gdn320k'),
          ('grpo', '+GRPO 200', 'grpo_dmk120k', 'grpo_gdn320k'),
          ('grpo_c', '+续训 500', 'grpo_dmk120k_c', 'grpo_gdn320k_c')]
rows, n_q = {}, None
for key, title, kd, kg in STAGES:
    fd, fg = os.path.join(ROOT, f'ceval_{kd}.json'), os.path.join(ROOT, f'ceval_{kg}.json')
    if not (os.path.exists(fd) and os.path.exists(fg)):
        print(f'[缺] {title}: dmk120k={os.path.exists(fd)} gdn={os.path.exists(fg)}')
        continue
    d, g = json.load(open(fd, encoding='utf-8')), json.load(open(fg, encoding='utf-8'))
    assert d['n'] == g['n'], (d['n'], g['n'])
    n_q = d['n']
    cd, cg = round(d['acc'] * d['n']), round(g['acc'] * g['n'])
    rows[key] = dict(title=title, ad=d['acc'] * 100, ag=g['acc'] * 100, cd=cd, cg=cg,
                     dsub=d['per_subject'], gsub=g['per_subject'])
print('C-Eval val：%d 题，48 科目，5-shot 字母 logit' % (n_q or 0))
print()
print('%-12s %11s %10s | %8s | %s | %s' % ('阶段', 'dmk@120k', 'GDN@320k', 'Δpp', '正确题数 dmk120k / GDN', 'dmk@160k（参照）'))
for key, r in rows.items():
    print('%-12s %10.2f%% %9.2f%% | %+7.2f  | %d / %d | %.2f%%' % (r['title'], r['ad'], r['ag'], r['ad'] - r['ag'], r['cd'], r['cg'], REF_CHAIN['dmk@160k'][key]))

print()
print('=== 预注册判读（机械执行）===')
ok_base = ok_sft = ok_mono = ok_final = None
try:
    lg = json.load(open(r'E:\OpenASH_loom\accept\sft_dmk120k\sft_log.json', encoding='utf-8'))
    vals = [x['val_loss'] for x in lg]
    ok_sft = all(math.isfinite(v) for v in vals) and vals[-1] < vals[0]
    mono = sum(1 for a, b in zip(vals, vals[1:]) if b <= a)
    print('0. SFT 健康度：验证 loss 逐点 %s → 末值 %.4f（首值 %.4f）；单调下降 %d/%d 段 → %s'
          % (' '.join('%.3f' % v for v in vals), vals[-1], vals[0], mono, len(vals) - 1, 'PASS' if ok_sft else 'FAIL'))
    ok_base = vals[-1] < REF_SFT_LOSS['dmk@160k']
    print('1. 【主判据】底座检验：dmk@120k 底座的 SFT 终点验证 loss %.4f  对  dmk@160k 底座的 %.4f（%+.4f）；参照 dms %.4f、GDN %.4f → %s'
          % (vals[-1], REF_SFT_LOSS['dmk@160k'], vals[-1] - REF_SFT_LOSS['dmk@160k'], REF_SFT_LOSS['dms@160k'], REF_SFT_LOSS['GDN@320k'],
             '成立：3 epoch 底座在下游也更好' if ok_base else '不成立：预训练困惑度的优势没有传导到下游'))
except Exception as e:
    print('1. 底座检验：读取 SFT 日志失败 %r' % (e,))
if 'sft' in rows:
    r = rows['sft']
    d = r['ad'] - r['ag']
    print('2. SFT 后 C-Eval（只记录）：dmk@120k %.2f%% 对 GDN %.2f%%（Δ %+.2fpp）；dmk@160k 底座为 %.2f%%'
          % (r['ad'], r['ag'], d, REF_CHAIN['dmk@160k']['sft']))
if all(k in rows for k in ('sft', 'grpo', 'grpo_c')):
    r0, r1, r2 = rows['sft'], rows['grpo'], rows['grpo_c']
    ok_mono = r0['ad'] <= r1['ad'] <= r2['ad']
    print('3. 链单调性：SFT %.2f → GRPO %.2f → 续训 %.2f → %s（dmk@160k 底座：22.72 → 26.24 → 27.36）'
          % (r0['ad'], r1['ad'], r2['ad'], 'PASS（单调不降）' if ok_mono else 'FAIL（非单调）'))
    d = r2['ad'] - r2['ag']
    z = abs(r2['cd'] - r2['cg']) / math.sqrt(r2['cd'] + r2['cg'])
    ok_final = d >= 0
    print('4. 终点：dmk@120k %.2f%% 对 GDN %.2f%%，Δ %+.2fpp（正确题 %d 对 %d，z≈%.2f）→ %s；%s'
          % (r2['ad'], r2['ag'], d, r2['cd'], r2['cg'], z, '不劣于 GDN' if d >= 0 else '劣于 GDN',
             '统计上不可区分（z < 2）' if z < 2 else '差异显著（z ≥ 2）'))
print('5. 旗舰候选规则：主判据成立 且 链单调 且 终点不劣于 GDN → dmk@120k 列为旗舰候选（待第二种子确认后替换 dmk@160k）；否则 dmk@160k 不变')
if ok_base is not None and ok_mono is not None and ok_final is not None:
    cand = ok_base and ok_mono and ok_final
    print('   → %s' % ('dmk@120k 列为旗舰候选（待第二种子确认）' if cand else 'dmk@160k 保持为旗舰'))

if rows:
    print()
    print('=== 逐科配对（终点阶段，dmk@120k 正确率 − GDN 正确率，pp；前 8 / 后 8）===')
    r = rows[list(rows)[-1]]
    diffs = sorted(((r['dsub'][s] - r['gsub'][s]) * 100, s) for s in r['dsub'] if s in r['gsub'])
    print('  dmk@120k 领先最大：' + '  '.join('%s %+.0f' % (s, v) for v, s in diffs[::-1][:8]))
    print('  dmk@120k 落后最大：' + '  '.join('%s %+.0f' % (s, v) for v, s in diffs[:8]))

print()
print('VERDICT: %s | SFT 健康 %s | 底座检验 %s | 链单调 %s | 终点 %s' % (
    '链完整' if all(k in rows for k in ('pre', 'sft', 'grpo', 'grpo_c')) else '链不完整',
    'PASS' if ok_sft else ('FAIL' if ok_sft is not None else '—'),
    '成立' if ok_base else ('不成立' if ok_base is not None else '—'),
    'PASS' if ok_mono else ('FAIL' if ok_mono is not None else '—'),
    ('不劣于 GDN' if ok_final else '劣于 GDN') if ok_final is not None else '—'))
sys.exit(0 if rows else 1)
