# -*- coding: utf-8 -*-
"""cmp_val_curves.py — 训练期验证困惑度逐步对齐（dn@80k 对 dms/dme/dmh@80k；GDN@160k 按等 token 对齐）
训练期 val = 256 个验证窗口的 ppl（每 8000 步一次），只是同协议下的快速指标；正式裁决以官方 bench 为准。
GDN@160k 用 bs16×384 训练，等 token 对应 dn 的 2 倍步数（仅当其日志确为 bs16 时成立，自行核对）。
"""
import json
import math
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
runs = [('dn', r'E:\OpenASH_loom\full_v53dn_80k\train_log.json'),
        ('dms', r'F:\OpenASH2605\full_v53dms_80k\train_log.json'),
        ('dme', r'F:\OpenASH2605\full_v53dme_80k\train_log.json'),
        ('dmh', r'F:\OpenASH2605\full_v53dmh_80k\train_log.json'),
        ('gdn', r'F:\OpenASH2605\full_gdn_160k\train_log.json')]
curves, meta = {}, {}
for tag, p in runs:
    try:
        d = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        print('%-4s 读取失败 %s' % (tag, repr(e)[:80]))
        continue
    lg = d['log'] if isinstance(d, dict) else d
    if lg and not any('val_loss' in r for r in lg):
        print('%-4s 日志条目键: %s' % (tag, sorted(lg[0].keys())))
    curves[tag] = {r['step']: math.exp(r['val_loss']) for r in lg if 'val_loss' in r}
    meta[tag] = {k: v for k, v in d.items() if k != 'log'} if isinstance(d, dict) else {}
    print('%-4s eval steps %s | %s' % (tag, sorted(curves[tag]), meta[tag]))
print()
d, m, e, h, g = (curves.get(k, {}) for k in ('dn', 'dms', 'dme', 'dmh', 'gdn'))
print('%7s %8s %8s %8s %8s %10s | %10s | %s' % (
    'step', 'dn', 'dms', 'dme', 'dmh', 'dn vs dms', 'dn vs dme', 'gdn@2x步(等token)'))
for s in sorted(d):
    if s not in m:
        continue
    print('%7d %8.2f %8.2f %8s %8s %+9.2f%% %+9.2f%% | %s' % (
        s, d[s], m[s],
        '%.2f' % e[s] if s in e else '-',
        '%.2f' % h[s] if s in h else '-',
        (d[s] / m[s] - 1) * 100,
        (d[s] / e[s] - 1) * 100 if s in e else float('nan'),
        '%.2f @%d' % (g[2 * s], 2 * s) if 2 * s in g else '-'))
print()
print('说明：负值 = dn 更好。训练期 val 与官方 bench 的窗口/长度口径不同，只用于同协议下的趋势判读。')
