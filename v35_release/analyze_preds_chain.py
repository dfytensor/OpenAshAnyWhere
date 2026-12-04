# -*- coding: utf-8 -*-
"""analyze_preds_chain.py — 验收链各阶段（预训 / SFT / GRPO / 续训）三个模型的字母先验分析；同一套 val 1250 题
   acc / chance（同先验的无知识期望）/ balanced（各金标字母上的命中率平均，无知识 = 25%）/ lift = acc − chance / 预测字母分布
   平衡准确率的标准误约 1.2pp（每字母约 312 题）。"""
import collections
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = r'E:\OpenASH_loom\accept'
L = 'ABCD'
models = [('GDN@320k', 'gdn320k'), ('dmk@160k', 'dmk160k'), ('dms@160k', 'dms160k')]
stages = [('预训', 'pre'), ('+SFT', 'sft'), ('+GRPO200', 'grpo'), ('+续训500', 'grpo_c')]
files = {
    'pre': {mk: os.path.join(ROOT, f'preds_{mk}_official.json') for _, mk in models},
}
for st in ('sft', 'grpo', 'grpo_c'):
    for m, mk in models:
        files[st][mk] = os.path.join(ROOT, f'preds_{st}_{mk}_official.json')


def analyze(p):
    if not os.path.exists(p):
        return None
    pr = json.load(open(p, encoding='utf-8'))
    n = len(pr)
    pg = collections.Counter(x['gold'] for x in pr)
    pp = collections.Counter(x['pred'] for x in pr)
    chance = sum(pp[l] / n * pg[l] / n for l in L)
    acc = sum(x['pred'] == x['gold'] for x in pr) / n
    bal = sum((sum(1 for x in pr if x['gold'] == l and x['pred'] == l) / pg[l]) for l in L) / 4
    return acc, chance, bal, {l: pp[l] / n for l in L}


print('%-10s %-9s %7s %8s %9s %8s | predicted letters' % ('stage', 'model', 'acc', 'chance', 'balanced', 'lift'))
for st_name, st in stages:
    for mn, mk in models:
        r = analyze(files[st][mk])
        if r is None:
            print('%-10s %-9s (missing)' % (st_name, mn))
            continue
        acc, ch, bal, pd = r
        print('%-10s %-9s %6.2f%% %7.2f%% %8.2f%% %+7.2f | %s' % (
            st_name, mn, acc * 100, ch * 100, bal * 100, (acc - ch) * 100, ' '.join('%s %.0f%%' % (l, pd[l] * 100) for l in L)))
    print()
