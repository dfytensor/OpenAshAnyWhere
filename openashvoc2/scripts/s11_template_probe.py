# -*- coding: utf-8 -*-
"""s11_template_probe.py — "模板（带槽位的框架）能省多少 token"的一阶估计。只在现有切分结果上做模拟，不改任何产物。

想法（用户提出）：把 "在 … 的 … 中"、"the … of the …" 这种由功能词 / 标点构成的框架收集成模板，
模板本身用一个 id 表示，槽位里的词用"槽位专属"的数位 id 编码。
    模板 = 字面 * 字面 * … * 字面      （* 是恰好一个现有单元的槽位；s 个槽位、s+1 个字面片段）

这里量三件事（全部在 OpenASHVoc2 现有的切分单元序列上）：
  1. 挖模板：在 LM 训练池（data/bpb/train_docs.jsonl，与留出集零重叠）上统计每种 (字面…, 槽, 字面…) 模式的出现次数，
     字面片段限定在高频"框架单元"里（功能词、标点、空白；按频次自动选）。
  2. 留出集上做最优的不重叠匹配（动态规划）：每匹配一次省下 = 各字面片段原有的 id 数之和 − 模板 id 数（模板进头部 = 1 个 id）。
  3. 报告：token 数下降多少、需要多少条模板、哪些模板最常用、1/2/3/4 个槽位各贡献多少。
这是上界性质的一阶估计：模板按"进头部、1 个 id"算，没有考虑它和现有短语回并的相互作用、头部被挤占的代价，
也没有考虑模型学不学得动（见 docs/04 第 10 节的 BPB 对照）。
用法：  .venv\\Scripts\\python.exe scripts\\s11_template_probe.py [--profile u16_ml] [--top 50000] [--mine-chars 40000000]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
BPB_POOL = os.path.join(C.DATA, 'bpb', 'train_docs.jsonl')
MAX_S = 4                     # 一个模板最多几个槽位
_VOC = None
_PAT = None


def _init(path, cpus, pat):
    global _VOC, _PAT
    if cpus:
        import psutil
        psutil.Process().cpu_affinity(cpus)
    _VOC = OpenASHVoc2(path)
    _PAT = pat


def _units(args):
    """一批文档 → [(单元列表, 每个单元现在的 id 数), ...]"""
    _, texts = args
    out = []
    for t in texts:
        us = _VOC.seg.cut(t)
        enc = _VOC._enc

        def n_ids(u):
            v = enc.get(u)
            return 1 if isinstance(v, int) else (len(v) if v is not None else 2)    # 头部 1 码；热区 2/3 码；其余按 2 码估
        cost = [n_ids(u) for u in us]
        out.append((us, cost))
    return out


def mine(docs, frame_n):
    """框架单元 = 频次最高的 frame_n 个短单元（≤ 8 字节、非空白）；统计模板出现次数。"""
    freq = Counter()
    for us, _ in docs:
        freq.update(us)
    frame = {}
    for u, n in freq.most_common():
        if len(u.encode('utf-8')) <= 8 and not u.isspace() and n >= 500:
            frame[u] = len(frame)
            if len(frame) >= frame_n:
                break
    inF = set(frame)
    pats = [Counter() for _ in range(MAX_S)]                 # pats[s-1]：s 个槽位的模板
    for us, _ in docs:
        n = len(us)
        for i in range(n):
            if us[i] not in inF:
                continue
            lits = [us[i]]
            for s in range(1, MAX_S + 1):
                j = i + 2 * s
                if j >= n or us[j] not in inF:
                    break
                lits.append(us[j])
                pats[s - 1][tuple(lits)] += 1
    return frame, pats


def best_match(us, cost):
    """最优不重叠匹配（动态规划）。返回省下的 id 数、用到的模板、按槽位数的省额。"""
    n = len(us)
    best = [0] * (n + 1)
    choice = [None] * (n + 1)
    for i in range(n - 1, -1, -1):
        b, ch = best[i + 1], None
        for s in range(1, MAX_S + 1):
            j = i + 2 * s
            if j >= n:
                break
            key = tuple(us[i + 2 * t] for t in range(s + 1))
            if key in _PAT:
                v = sum(cost[i + 2 * t] for t in range(s + 1)) - 1 + best[j + 1]
                if v > b:
                    b, ch = v, (key, j + 1)
        best[i], choice[i] = b, ch
    used, by_slots, i = Counter(), Counter(), 0
    while i < n:
        if choice[i]:
            key, j = choice[i]
            used[key] += 1
            by_slots[len(key) - 1] += sum(cost[i + 2 * t] for t in range(len(key))) - 1
            i = j
        else:
            i += 1
    return best[0], used, by_slots


def _eval_chunk(args):
    _, docs = args
    old = new = 0
    used, by_slots = Counter(), Counter()
    for us, cost in docs:
        sav, u, bs = best_match(us, cost)
        old += sum(cost)
        new += sum(cost) - sav
        used.update(u)
        by_slots.update(bs)
    return old, new, used, by_slots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='u16_ml')
    ap.add_argument('--tops', default='2000,10000,50000', help='各保留多少条模板（按 出现次数×槽位数 排序）')
    ap.add_argument('--mine-chars', type=int, default=40_000_000)
    ap.add_argument('--frame-n', type=int, default=300)
    ap.add_argument('--cpus', default='0,1,2,3,16,17,18,19,20,21')
    ap.add_argument('--out', default=os.path.join(C.RESULTS, 'template_probe.json'))
    a = ap.parse_args()
    path = os.path.join(C.ARTIFACTS, a.profile)
    cpus = [int(x) for x in a.cpus.split(',') if x.strip()]
    W = len(cpus)
    t0 = time.time()

    def chunks_of(texts, src, size):
        return [(src, texts[i:i + size]) for i in range(0, len(texts), size)]

    # ---- 1. 挖模板（LM 训练池的前 N 个字符）
    texts, nchar = [], 0
    for d in C.iter_jsonl(BPB_POOL):
        if nchar >= a.mine_chars:
            break
        texts.append(d['text'])
        nchar += len(d['text'])
    with Pool(W, initializer=_init, initargs=(path, cpus, None)) as pool:
        docs = []
        for r in pool.imap(_units, chunks_of(texts, 'mine', 300), chunksize=2):
            docs.extend(r)
    print('挖掘语料：%d 篇 / %.0f M 字符 / %d 个单元，切分 %.0fs' % (len(docs), nchar / 1e6, sum(len(u) for u, _ in docs), time.time() - t0), flush=True)
    frame, pats = mine(docs, a.frame_n)
    cand = []
    for s in range(1, MAX_S + 1):
        for key, n in pats[s - 1].items():
            cand.append((n * s, key, n, s))
    cand.sort(key=lambda x: -x[0])
    print('框架单元 %d 个（按频次）：%s' % (len(frame), ' | '.join(list(frame)[:50])), flush=True)
    for s in range(1, MAX_S + 1):
        print('  %d 个槽位的模板：出现 ≥10 的 %d 条，≥100 的 %d 条，≥1000 的 %d 条' % (
            s, sum(1 for n in pats[s - 1].values() if n >= 10), sum(1 for n in pats[s - 1].values() if n >= 100),
            sum(1 for n in pats[s - 1].values() if n >= 1000)))
    for s in range(1, MAX_S + 1):
        top = [c for c in cand if c[3] == s][:6]
        print('  %d 个槽位、最省的：%s' % (s, ' | '.join('%s ×%d' % (' * '.join(k), n) for _, k, n, _ in top)), flush=True)
    total_ids = sum(sum(c) for _, c in docs)
    # ---- 2. 留出集上估计
    sets = ['zh_ufw', 'zh_sft', 'zh_mm', 'en_ufw', 'en_gut', 'code_repo', 'xlang', 'ru']
    ev = []
    for s in sets:
        docs_s = C.read_docs(C.eval_path(s))[:600]
        ev += chunks_of(docs_s, s, 60)
    with Pool(W, initializer=_init, initargs=(path, cpus, None)) as pool:
        ev_docs = pool.imap(_units, ev, chunksize=2)
        ev_docs = [(src, r) for (src, _), r in zip(ev, ev_docs)]
    res = {'profile': a.profile, 'mine_chars': nchar, 'frame_units': len(frame), 'frame_sample': list(frame)[:80],
           'pattern_counts': {str(s): {'>=10': sum(1 for n in pats[s - 1].values() if n >= 10), '>=100': sum(1 for n in pats[s - 1].values() if n >= 100),
                                         '>=1000': sum(1 for n in pats[s - 1].values() if n >= 1000)} for s in range(1, MAX_S + 1)}, 'sets': {}}
    print('留出集：%s' % ', '.join('%s %d 篇' % (s, sum(1 for e in ev_docs if e[0] == s)) for s in sets), flush=True)
    for top in [int(x) for x in a.tops.split(',') if x]:
        pat = {key: 1 for _, key, _, _ in cand[:top]}
        with Pool(W, initializer=_init, initargs=(path, cpus, pat)) as pool:
            outs = pool.map(_eval_chunk, ev_docs, chunksize=3)
        old = new = 0
        used, by_slots = Counter(), Counter()
        per = {s: [0, 0] for s in sets}
        for (src, _), (o, nw, u, bs) in zip(ev_docs, outs):
            per[src][0] += o
            per[src][1] += nw
            old += o
            new += nw
            used.update(u)
            by_slots.update(bs)
        res['sets'][top] = {'old': old, 'new': new, 'per_set': per, 'by_slots': dict(by_slots), 'top_templates': [(k, n) for k, n in used.most_common(40)]}
        print('\n模板 %6d 条（头部多占这么多位置）：全部 %d → %d 个 id（−%.1f%%）' % (len(pat), old, new, 100 * (1 - new / old)))
        print('  ' + ' | '.join('%s −%.1f%%' % (s, 100 * (1 - per[s][1] / max(1, per[s][0]))) for s in sets))
        print('  按槽位数：' + ' | '.join('%d 槽 %.0f%%' % (s, 100 * by_slots.get(s, 0) / max(1, old - new)) for s in range(1, MAX_S + 1) if old > new))
        print('  用得最多的：%s' % ' | '.join('%s ×%d' % (' * '.join(k), n) for k, n in used.most_common(20)), flush=True)
    # ---- 3. 挖掘语料自身（样本内）的省额：和留出集比，差多少就是模板的"过拟合"
    pat = {key: 1 for _, key, _, _ in cand[:max(int(x) for x in a.tops.split(',') if x)]}
    with Pool(W, initializer=_init, initargs=(path, cpus, pat)) as pool:
        outs = pool.map(_eval_chunk, [('mine', docs[i:i + 200]) for i in range(0, len(docs), 200)], chunksize=2)
    o = sum(x[0] for x in outs)
    nw = sum(x[1] for x in outs)
    print('\n样本内（挖掘语料自己，同样 %d 条模板）：%d → %d 个 id（−%.1f%%）' % (len(pat), o, nw, 100 * (1 - nw / o)), flush=True)
    res['in_sample'] = {'templates': len(pat), 'old': o, 'new': nw}
    print('\n用时 %.0fs → %s' % (time.time() - t0, a.out))
    json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
