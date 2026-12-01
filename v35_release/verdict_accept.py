# -*- coding: utf-8 -*-
"""verdict_accept.py — ACCEPT-终局（新旗舰 dms@160k 的 SFT → C-Eval → GRPO 验收链，配对 GDN@320k）的预注册判读执行器
判据先于结果成文（REPORT_v35.md「📐 预注册：ACCEPT-终局」，2026-12-01 发射前），本脚本只做机械执行。
输入：F:\\OpenASH2605\\ceval_*.json（eval_ceval.py 产出；per_subject 有逐科正确率，但无逐题作答，
      故配对检验只能用 McNemar 的近似下界：|Δcorrect| 相对 √(n_dms + n_gdn) 的 z 值）。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = r'F:\OpenASH2605'
STAGES = [('pre', '预训', 'full_v53dms_160k', 'full_gdn_320k'),
          ('sft', '+SFT', 'sft_dms160k', 'sft_gdn320k'),
          ('grpo', '+GRPO 200', 'grpo_dms160k', 'grpo_gdn320k'),
          ('grpo_c', '+续训 500', 'grpo_dms160k_c', 'grpo_gdn320k_c')]
rows, n_q = {}, None
for key, title, kd, kg in STAGES:
    fd, fg = os.path.join(ROOT, f'ceval_{kd}.json'), os.path.join(ROOT, f'ceval_{kg}.json')
    if not (os.path.exists(fd) and os.path.exists(fg)):
        print(f'[缺] {title}: dms={os.path.exists(fd)} gdn={os.path.exists(fg)}')
        continue
    d, g = json.load(open(fd, encoding='utf-8')), json.load(open(fg, encoding='utf-8'))
    assert d['n'] == g['n'], (d['n'], g['n'])
    n_q = d['n']
    cd, cg = round(d['acc'] * d['n']), round(g['acc'] * g['n'])
    rows[key] = dict(title=title, ad=d['acc'] * 100, ag=g['acc'] * 100, cd=cd, cg=cg,
                     dsub=d['per_subject'], gsub=g['per_subject'])
print('C-Eval val：%d 题，48 科目，5-shot 字母 logit' % (n_q or 0))
print()
print('%-12s %10s %10s | %8s | %s' % ('阶段', 'dms@160k', 'GDN@320k', 'Δpp', '正确题数 dms / GDN'))
for key, r in rows.items():
    print('%-12s %9.2f%% %9.2f%% | %+7.2f  | %d / %d' % (r['title'], r['ad'], r['ag'], r['ad'] - r['ag'], r['cd'], r['cg']))

print()
print('=== 预注册判读（机械执行）===')
ok_sft = ok_mono = ok_final = None
if 'sft' in rows and 'pre' in rows:
    try:
        lg = json.load(open(r'E:\OpenASH_loom\accept\sft_dms160k\sft_log.json', encoding='utf-8'))
        vals = [x['val_loss'] for x in lg]
        ok_sft = all(math.isfinite(v) for v in vals) and vals[-1] < vals[0]
        mono = sum(1 for a, b in zip(vals, vals[1:]) if b <= a)
        print('1. SFT 健康度：dms SFT 验证 loss 逐点 %s → 末值 %.4f（首值 %.4f）；单调下降 %d/%d 段 → %s'
              % (' '.join('%.3f' % v for v in vals), vals[-1], vals[0], mono, len(vals) - 1, 'PASS' if ok_sft else 'FAIL'))
    except Exception as e:
        print('1. SFT 健康度：读取 SFT 日志失败 %r' % (e,))
if 'sft' in rows:
    r = rows['sft']
    d = r['ad'] - r['ag']
    tag = '不劣于 GDN' if d >= 0 else '劣于 GDN'
    band = '统计上不可区分（|Δ| < 1.5pp）' if abs(d) < 1.5 else '差异超出噪声带'
    print('2. SFT 后 C-Eval：dms %.2f%% 对 GDN %.2f%%，Δ %+.2fpp → %s；%s' % (r['ad'], r['ag'], d, tag, band))
if all(k in rows for k in ('sft', 'grpo', 'grpo_c')):
    r0, r1, r2 = rows['sft'], rows['grpo'], rows['grpo_c']
    ok_mono = r0['ad'] <= r1['ad'] <= r2['ad']
    print('3. dms 链单调性：SFT %.2f → GRPO %.2f → 续训 %.2f → %s' % (r0['ad'], r1['ad'], r2['ad'], 'PASS（单调不降）' if ok_mono else 'FAIL（非单调）'))
    g0, g1, g2 = rows['sft'], rows['grpo'], rows['grpo_c']
    print('   GDN 链：SFT %.2f%% → GRPO %.2f%% → 续训 %.2f%%' % (rows['sft']['ag'], rows['grpo']['ag'], rows['grpo_c']['ag']))
    d = r2['ad'] - r2['ag']
    # McNemar 近似：只知道两模型各自的正确数；可分辨的下界用 discordant 对数的上界 √(n_d + n_g)
    z = abs(r2['cd'] - r2['cg']) / math.sqrt(r2['cd'] + r2['cg'])
    ok_final = d >= 0
    print('4. 终点对比：dms %.2f%% 对 GDN %.2f%%，Δ %+.2fpp（正确题 %d 对 %d，z≈%.2f）→ %s；%s'
          % (r2['ad'], r2['ag'], d, r2['cd'], r2['cg'], z, '不劣于 GDN' if d >= 0 else '劣于 GDN',
             '统计上不可区分（z < 2）' if z < 2 else '差异显著（z ≥ 2）'))
print('5. 参照（不同底座，仅作量级参考）：F1 旗舰的四阶段链 23 → 24.08 → 25.36 → 26.56%；随机线 25%')
print('6. 诚实条款：绝对水平受 0.5–2B token 预训练规模的本底限制；有效信号是同题配对差与链的单调性')

if rows:
    print()
    print('=== 逐科配对（终点阶段，dms 正确率 − GDN 正确率，pp；前 8 / 后 8）===')
    r = rows[list(rows)[-1]]
    diffs = sorted(((r['dsub'][s] - r['gsub'][s]) * 100, s) for s in r['dsub'] if s in r['gsub'])
    print('  dms 领先最大：' + '  '.join('%s %+.0f' % (s, v) for v, s in diffs[::-1][:8]))
    print('  dms 落后最大：' + '  '.join('%s %+.0f' % (s, v) for v, s in diffs[:8]))

print()
print('VERDICT: %s | SFT 后 %s | 终点 %s' % (
    '链完整' if all(k in rows for k in ('pre', 'sft', 'grpo', 'grpo_c')) else '链不完整',
    ('不劣于 GDN' if rows.get('sft', {}).get('ad', 0) >= rows.get('sft', {}).get('ag', 0) else '劣于 GDN') if 'sft' in rows else '—',
    ('不劣于 GDN' if ok_final else '劣于 GDN') if ok_final is not None else '—'))
sys.exit(0 if rows else 1)
