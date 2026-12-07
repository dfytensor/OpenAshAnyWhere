# -*- coding: utf-8 -*-
"""diag_lean_curves.py — LEAN-1 判读后的核对（只读，CPU，约 20 秒；事后分析，不是预注册判据）：
   1) 训练期验证 ppl 曲线并排：dx / dmn / dmk@80k_g3（同配方，每 8000 步）与 GDN@160k（bs16，同 token 数处）
   2) 同步数的训练 loss 配对差（每 100 步，两条 run 喂的是同一批数据）：dx − dmn 的带符号相对差
   3) 验证 ppl 相对差的均值 / 标准差 / 符号计数，并以 dmk_g3 对 dmn（两者只差位置嵌入）作离散度参照
   4) 等墙钟换算：用同一进程交替实测的每步耗时（timing_lean2.out：dx 158.0 / dmn 212.2 / GDN 129.7 ms，每步 12288 token），
      把「dx 训练 80k 步所用的墙钟」换算成 dmn 与 GDN 在同样的时间里能训到哪一步、那时的验证 ppl 是多少
"""
import json
import math
import os
import statistics
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
E, F = '/mnt/e/OpenASH_loom/', '/mnt/f/OpenASH2605/'
RUNS = [  # 名称, train_log.json, 验证字段
    ('dx', E + 'full_v53dx_80k/train_log.json', 'val_loss'),
    ('dmn', E + 'full_v53dmn_80k/train_log.json', 'val_loss'),
    ('dmk_g3', E + 'full_v53dmk_80k_g3/train_log.json', 'val_loss'),
    ('GDN@160k', F + 'full_gdn_160k/train_log.json', 'val'),
    ('GDN@320k', E + 'full_gdn_320k/train_log.json', 'val'),
]
MS = {'dx': 158.0, 'dmn': 212.2, 'GDN': 129.7}        # timing_lean2.out，同进程交替；GDN 取第一场（与 dx 同一进程）
data = {}
for name, p, key in RUNS:
    if not os.path.exists(p):
        print('missing:', p)
        continue
    r = json.load(open(p, encoding='utf-8'))
    lg = r['log']
    val = {e['step']: math.exp(e[key]) for e in lg if key in e}
    tr = {e['step']: e['loss'] for e in lg if 'step' in e}
    data[name] = (val, tr, r)
    print('%-9s params %s | steps %d | val points %d | 累计 ms/步 %.1f | span_seed %s' % (
        name, f"{r.get('params'):,}", max(tr), len(val), lg[-1]['ms_per_step'], r.get('span_seed', '-')))

val = {n: data[n][0] for n in data}
tr = {n: data[n][1] for n in data}
print()
print('=== 1. 训练期验证 ppl（dx / dmn / dmk_g3：每 8000 步 = 98.3M token；GDN@160k：bs16，取同 token 数处；括号内为 dx 对 dmn）===')
print('%7s | %16s | %8s %8s | %10s' % ('step', 'dx（对 dmn）', 'dmn', 'dmk_g3', 'GDN@160k'))
for s in sorted(val['dx']):
    print('%7d | %8.3f(%+5.1f%%) | %8.3f %8.3f | %10s' % (
        s, val['dx'][s], (val['dx'][s] / val['dmn'][s] - 1) * 100, val['dmn'][s], val['dmk_g3'][s],
        ('%.3f' % val['GDN@160k'][2 * s]) if 2 * s in val.get('GDN@160k', {}) else '-'))

print()
print('=== 3. 验证 ppl 相对差的统计（10 个验证点）===')
for a, b, note in (('dx', 'dmn', '本次：四个因素都不同（初值也不同）'), ('dmk_g3', 'dmn', '参照：只差位置嵌入'), ('dmk_g3', 'dx', '')):
    steps = sorted(set(val[a]) & set(val[b]))
    d = [(val[a][s] / val[b][s] - 1) * 100 for s in steps]
    last4 = [(val[a][s] / val[b][s] - 1) * 100 for s in steps[-4:]]
    print('  %-7s 对 %-4s：均值 %+.2f%% | 标准差 %.2f%% | 范围 %+.1f%% ~ %+.1f%% | 前者更高的点 %d/%d | 最后四点均值 %+.2f%%   %s' % (
        a, b, statistics.mean(d), statistics.stdev(d), min(d), max(d), sum(1 for x in d if x > 0), len(d), statistics.mean(last4), note))

print()
print('=== 2. 同步数的训练 loss 配对差（每 100 步；两条 run 喂同一批数据；正 = dx 的 loss 更高）===')
common = sorted(set(tr['dx']) & set(tr['dmn']))
for lo, hi in ((1, 1000), (1001, 5000), (5001, 20000), (20001, 40000), (40001, 60000), (60001, 80000), (40001, 80000)):
    pts = [s for s in common if lo <= s <= hi]
    rel = [(tr['dx'][s] - tr['dmn'][s]) / tr['dmn'][s] * 100 for s in pts]
    print('  步 %6d–%6d：%3d 个点 | 相对差均值 %+.2f%% | 中位数 %+.2f%% | 标准差 %.2f%% | dx 更低的点 %3d / %3d' % (
        lo, hi, len(pts), statistics.mean(rel), statistics.median(rel), statistics.stdev(rel), sum(1 for x in rel if x < 0), len(pts)))
ref = sorted(set(tr['dmk_g3']) & set(tr['dmn']))
rel = [(tr['dmk_g3'][s] - tr['dmn'][s]) / tr['dmn'][s] * 100 for s in ref if 40001 <= s <= 80000]
print('  参照 dmk_g3 对 dmn（步 40001–80000）：相对差均值 %+.2f%% | 中位数 %+.2f%% | 标准差 %.2f%%' % (
    statistics.mean(rel), statistics.median(rel), statistics.stdev(rel)))


def ppl_at(name, step):
    """验证 ppl 在 step 处的值：按 log(ppl) 对 step 线性插值；返回 (插值值, 左邻步, 左邻值, 右邻步, 右邻值)。"""
    v = val[name]
    if step in v:
        return v[step], step, v[step], step, v[step]
    ks = sorted(v)
    lo = max(k for k in ks if k < step)
    hi = min(k for k in ks if k > step)
    t = (step - lo) / (hi - lo)
    y = math.exp(math.log(v[lo]) * (1 - t) + math.log(v[hi]) * t)
    return y, lo, v[lo], hi, v[hi]


print()
print('=== 4. 等墙钟换算（事后；每步 12288 token 的耗时取自同进程实测 timing_lean2.out）===')
W = 80000 * MS['dx']                     # dx 训练 80k 步的墙钟（毫秒）
for name, tok_per_step in (('dx', 12288), ('dmn', 12288)):
    steps = W / MS[name]
    toks = steps * tok_per_step / 1e9
    y, lo, vlo, hi, vhi = ppl_at(name, steps)
    print('  同样的墙钟里：%-4s 能训到 %6.1f 千步 = %.3f B token | 该处的验证 ppl ≈ %.3f（相邻两点：%dk %.3f / %dk %.3f）' % (
        name, steps / 1e3, toks, y, lo // 1000, vlo, hi // 1000, vhi))
print('  每 token 耗时（同进程，每步 12288 token）：GDN %.0f ns | dx %.0f ns | dmn %.0f ns → GDN 跑完同样多的 token 所需墙钟是 dx 的 %.0f%%。' % (
    MS['GDN'] / 12288 * 1e6, MS['dx'] / 12288 * 1e6, MS['dmn'] / 12288 * 1e6, MS['GDN'] / MS['dx'] * 100))
print('  GDN 旧配方是 bs16（每步 6144 token），训练期验证 ppl 与上面的 bs32 协议不同步，这里不做它在同样墙钟下的插值')
print('  （GDN@320k 是另一条 32 万步的学习率调度，曲线不能外推）。')
print('  读法：每步耗时是同一夜同一进程量的，验证 ppl 是各自 run 的训练期验证（每 8000 步、256 个验证窗），单点离散约 ±2.4%。')
print('DIAG LEAN CURVES DONE')
