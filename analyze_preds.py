# -*- coding: utf-8 -*-
"""analyze_preds.py — 选项字母先验诊断：预训模型的 C-Eval 成绩里，有多少只是"预测字母的分布"与"金标字母的分布"的碰撞
   对每个 (模型, 口径) 的逐题预测：
     acc            实际准确率
     chance         同一个字母先验在"无知识"下的期望准确率 Σ_L p_pred(L)·p_gold(L)
     balanced_acc   平衡准确率 = 各金标字母上的命中率平均（消除金标字母不均衡的影响；无知识 = 25%）
     lift           acc − chance：> 0 才是超出字母先验的信号
   并给出各模型预测字母分布与金标分布。配对口径：同一套 val 1250 题。
"""
import collections
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = r'E:\OpenASH_loom\accept'
L = 'ABCD'
rows = []
gold = None
for tag in ('official', 's0'):
    for m in ('gdn320k', 'dmk160k', 'dms160k'):
        p = os.path.join(ROOT, f'preds_{m}_{tag}.json')
        if not os.path.exists(p):
            print('missing', p)
            continue
        pr = json.load(open(p, encoding='utf-8'))
        n = len(pr)
        pg = collections.Counter(x['gold'] for x in pr)
        pp = collections.Counter(x['pred'] for x in pr)
        if gold is None:
            gold = {k: v / n for k, v in pg.items()}
        chance = sum(pp[l] / n * pg[l] / n for l in L)
        acc = sum(x['pred'] == x['gold'] for x in pr) / n
        bal = sum((sum(1 for x in pr if x['gold'] == l and x['pred'] == l) / pg[l]) for l in L) / 4
        rows.append((tag, m, acc, chance, bal, pp, n))
print('gold letter distribution: ' + ' '.join('%s %.1f%%' % (l, gold[l] * 100) for l in L))
print()
print('%-9s %-8s %7s %8s %9s %8s | predicted letters' % ('setting', 'model', 'acc', 'chance', 'balanced', 'lift'))
for tag, m, acc, ch, bal, pp, n in rows:
    print('%-9s %-8s %6.2f%% %7.2f%% %8.2f%% %+7.2f | %s' % (
        tag, m, acc * 100, ch * 100, bal * 100, (acc - ch) * 100,
        ' '.join('%s %.0f%%' % (l, pp[l] / n * 100) for l in L)))
