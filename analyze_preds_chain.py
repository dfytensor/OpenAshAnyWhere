# -*- coding: utf-8 -*-
"""analyze_preds_chain.py — 验收链各阶段（预训 / SFT / GRPO / 续训）三个模型的字母先验分析与配对检验；同一套 val 1250 题
   acc / chance（同先验的无知识期望）/ balanced（各金标字母上的命中率平均，无知识 = 25%）/ lift = acc − chance / 预测字母分布
   配对：dmk 对 GDN、dms 对 GDN 的逐题正确性 → Δacc、McNemar 精确检验（二项）p 值。
   平衡准确率的标准误约 1.2pp（每字母约 312 题）。"""
import collections
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = r'E:\OpenASH_loom\accept'
L = 'ABCD'
models = [('GDN@320k', 'gdn320k'), ('dmk@160k', 'dmk160k'), ('dms@160k', 'dms160k')]
stages = [('预训', 'pre'), ('+SFT', 'sft'), ('+GRPO200', 'grpo'), ('+续训500', 'grpo_c')]
dir_of = {'pre': '{mk}', 'sft': 'sft_{mk}', 'grpo': 'grpo_{mk}', 'grpo_c': 'grpo_{mk}_c'}
files = {st: {mk: os.path.join(ROOT, 'preds_%s_official.json' % dir_of[st].format(mk=mk)) for _, mk in models}
         for _, st in stages}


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
    return pr, acc, chance, bal, {l: pp[l] / n for l in L}


def mcnemar_p(b, c):
    """精确 McNemar：不计平局，b + c 个不一致对中较少一侧的二项尾概率（双侧）"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


print('%-10s %-9s %7s %8s %9s %8s | predicted letters' % ('stage', 'model', 'acc', 'chance', 'balanced', 'lift'))
res = {}
for st_name, st in stages:
    for mn, mk in models:
        r = analyze(files[st][mk])
        if r is None:
            print('%-10s %-9s (missing %s)' % (st_name, mn, os.path.basename(files[st][mk])))
            continue
        pr, acc, ch, bal, pd = r
        res[(st, mk)] = pr
        print('%-10s %-9s %6.2f%% %7.2f%% %8.2f%% %+7.2f | %s' % (
            st_name, mn, acc * 100, ch * 100, bal * 100, (acc - ch) * 100, ' '.join('%s %.0f%%' % (l, pd[l] * 100) for l in L)))
    print()

print('=== 配对检验（同一套题；Δ = 模型 − GDN 的正确率差；McNemar 精确 p）===')
print('%-10s %-9s %8s %10s %12s %8s' % ('stage', 'model', 'Δacc', 'only-model', 'only-GDN', 'p'))
for st_name, st in stages:
    g = res.get((st, 'gdn320k'))
    for mn, mk in models[1:]:
        k = res.get((st, mk))
        if g is None or k is None:
            continue
        assert len(g) == len(k)
        cg = [x['pred'] == x['gold'] for x in g]
        ck = [x['pred'] == x['gold'] for x in k]
        only_k = sum(1 for a, b in zip(ck, cg) if a and not b)
        only_g = sum(1 for a, b in zip(ck, cg) if b and not a)
        d = (sum(ck) - sum(cg)) / len(cg) * 100
        print('%-10s %-9s %+7.2f  %10d %12d %8.3f' % (st_name, mn, d, only_k, only_g, mcnemar_p(only_k, only_g)))
    print()
