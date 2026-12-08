# -*- coding: utf-8 -*-
"""diag_lean2_curves.py — LEAN-2 判读后的核对（只读，CPU，约 20 秒；事后分析，不是预注册判据）。
   三条同配方的 run：dy（dx + 满秩词嵌入）、dx（精简版）、dmn（现状），每 8000 步的训练期验证 ppl 与每 100 步的训练 loss。
   1) 验证 ppl 曲线并排（含 GDN@160k 在同 token 数处）
   2) 两两的验证 ppl 相对差统计（十个点）
   3) 同步数的训练 loss 配对差（三条 run 喂的是同一批数据）
   4) 等墙钟换算：每步耗时取自同一进程的实测（timing_dy.out：dy 140.4 / dx 148.8 / dmn 200.0 / GDN 121.8 ms，每步 12288 token）"""
import json
import math
import os
import statistics
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
E, F = '/mnt/e/OpenASH_loom/', '/mnt/f/OpenASH2605/'
RUNS = [
    ('dy', E + 'full_v53dy_80k/train_log.json', 'val_loss'),
    ('dx', E + 'full_v53dx_80k/train_log.json', 'val_loss'),
    ('dmn', E + 'full_v53dmn_80k/train_log.json', 'val_loss'),
    ('dmk_g3', E + 'full_v53dmk_80k_g3/train_log.json', 'val_loss'),
    ('GDN@160k', F + 'full_gdn_160k/train_log.json', 'val'),
]
MS = {'dy': 140.4, 'dx': 148.8, 'dmn': 200.0, 'GDN': 121.8}
val, tr, info = {}, {}, {}
for name, p, key in RUNS:
    if not os.path.exists(p):
        print('missing:', p)
        continue
    r = json.load(open(p, encoding='utf-8'))
    val[name] = {e['step']: math.exp(e[key]) for e in r['log'] if key in e}
    tr[name] = {e['step']: e['loss'] for e in r['log'] if 'step' in e}
    info[name] = r
    print('%-9s 参数 %s | 步数 %d | 验证点 %d | 累计 ms/步 %.1f' % (name, f"{r.get('params'):,}", max(tr[name]), len(val[name]), r['log'][-1]['ms_per_step']))

print()
print('=== 1. 训练期验证 ppl（每 8000 步 = 98.3M token；括号内为对 dmn 的相对变化，负 = 更好；GDN@160k 是 bs16，取同 token 数处）===')
print('%7s | %18s | %18s | %8s | %10s' % ('step', 'dy（对 dmn）', 'dx（对 dmn）', 'dmn', 'GDN@160k'))
for s in sorted(val['dy']):
    print('%7d | %8.3f(%+5.1f%%) | %8.3f(%+5.1f%%) | %8.3f | %10s' % (
        s, val['dy'][s], (val['dy'][s] / val['dmn'][s] - 1) * 100, val['dx'][s], (val['dx'][s] / val['dmn'][s] - 1) * 100,
        val['dmn'][s], ('%.3f' % val['GDN@160k'][2 * s]) if 2 * s in val['GDN@160k'] else '-'))

print()
print('=== 2. 验证 ppl 相对差的统计（十个验证点；前者 ÷ 后者 − 1）===')
for a, b in (('dy', 'dmn'), ('dy', 'dx'), ('dx', 'dmn'), ('dmk_g3', 'dmn'), ('dy', 'dmk_g3')):
    steps = sorted(set(val[a]) & set(val[b]))
    d = [(val[a][s] / val[b][s] - 1) * 100 for s in steps]
    first6, last4 = d[:6], d[-4:]
    print('  %-6s 对 %-6s：十点均值 %+.2f%%（标准差 %.2f%%，范围 %+.1f ~ %+.1f，前者更低的点 %d/10）| 前六点（8k–48k）均值 %+.2f%% | 后四点（56k–80k）均值 %+.2f%% | 末点 %+.2f%%' % (
        a, b, statistics.mean(d), statistics.stdev(d), min(d), max(d), sum(1 for x in d if x < 0),
        statistics.mean(first6), statistics.mean(last4), d[-1]))

print()
print('=== 3. 同步数的训练 loss 配对差（每 100 步；同一批数据；正 = 前者的 loss 更高）===')
for a, b in (('dy', 'dmn'), ('dx', 'dmn'), ('dy', 'dx')):
    common = sorted(set(tr[a]) & set(tr[b]))
    row = '%-4s 对 %-4s：' % (a, b)
    for lo, hi in ((1001, 20000), (20001, 40000), (40001, 60000), (60001, 80000), (40001, 80000)):
        rel = [(tr[a][s] - tr[b][s]) / tr[b][s] * 100 for s in common if lo <= s <= hi]
        row += ' %dk–%dk %+.2f%%（%d/%d）|' % (lo // 1000, hi // 1000, statistics.mean(rel), sum(1 for x in rel if x < 0), len(rel))
    print('  ' + row)


def ppl_at(name, step):
    v = val[name]
    if step in v:
        return v[step], step, v[step], step, v[step]
    ks = sorted(v)
    lo = max(k for k in ks if k < step)
    hi = min(k for k in ks if k > step)
    t = (step - lo) / (hi - lo)
    return math.exp(math.log(v[lo]) * (1 - t) + math.log(v[hi]) * t), lo, v[lo], hi, v[hi]


print()
print('=== 4. 等墙钟换算（事后；每步耗时取自同进程实测 timing_dy.out）===')
W = 80000 * MS['dy']
for name in ('dy', 'dx', 'dmn'):
    steps = W / MS[name]
    y, lo, vlo, hi, vhi = ppl_at(name, steps)
    print('  dy 训练 80k 步的墙钟里：%-4s 能训到 %6.1f 千步 = %.3f B token | 该处验证 ppl ≈ %.3f（相邻两点：%dk %.3f / %dk %.3f）' % (
        name, steps / 1e3, steps * 12288 / 1e9, y, lo // 1000, vlo, hi // 1000, vhi))
print('  每 token 耗时（同进程）：GDN %.0f ns | dy %.0f ns | dx %.0f ns | dmn %.0f ns → GDN 跑同样多的 token 所需墙钟是 dy 的 %.0f%%。' % (
    MS['GDN'] / 12288 * 1e6, MS['dy'] / 12288 * 1e6, MS['dx'] / 12288 * 1e6, MS['dmn'] / 12288 * 1e6, MS['GDN'] / MS['dy'] * 100))
print('  读法：验证 ppl 是训练期验证（256 个验证窗），单点离散约 ±2.4%；GDN 旧配方是 bs16，不做它在同样墙钟下的插值。')
print('DIAG LEAN2 CURVES DONE')
