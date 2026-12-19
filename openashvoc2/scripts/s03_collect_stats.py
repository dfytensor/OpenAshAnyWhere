# -*- coding: utf-8 -*-
"""s03_collect_stats.py — 统计阶段 1：rjieba raw token 频次（全量统计语料）+ 2/3/4-gram 频次（限量）。

产物（results/）：
    raw_unigram.pkl   {'counts': {source: Counter}, 'chars': {source: int}, 'tokens': {source: int}}
    ngrams.npz        k2,c2,k3,c3,k4,c4  （键 = 4 个 uint16 token id 拼成的 uint64，见 stats.key_tokens）
    tid_list.json     token id 表（按加权频次取前 65535 个 raw token；65535 = 屏障）
    s03_summary.json
用法：  .venv\\Scripts\\python.exe scripts\\s03_collect_stats.py [--workers 16]
"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2 import stats as ST  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# n-gram 统计的 token 上限（按来源）；短语候选只需要足够的样本，不必全量
NGRAM_CAP = {'zh_ufw': 120e6, 'en_ufw': 40e6, 'zh_mm': 30e6, 'mm_tail': 12e6, 'en_mm': 12e6, 'zh_sft': 12e6,
             'zh_wiki': 15e6, 'code_stack': 15e6, 'code_repo': 10e6, 'en_gut': 1e9, 'xlang': 1e9, 'ru': 6e6}
TOP_TID = 65535


def reduce_tables(ks, cs):
    k = np.concatenate(ks)
    c = np.concatenate(cs).astype(np.uint64)
    del ks, cs
    order = np.argsort(k, kind='stable')
    k, c = k[order], c[order]
    uniq, start = np.unique(k, return_index=True)
    return uniq, np.add.reduceat(c, start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--skip-raw', action='store_true')
    ap.add_argument('--rule', default='r4', help='短语合法性规则：r1 保守 / r2 均衡 / r4 默认 / r3 最大（见 stats.py）')
    ap.add_argument('--no-attach-space', action='store_true',
                    help='关闭"前导空格贴到词上"（消融用；默认开启：\' the\' 是一个原子单元，同 BPE 的预切分）')
    ap.add_argument('--wide-letters', action='store_true',
                    help='宽模式成词（多语言版）：组合符号进词、假名 / 谚文成词；必须配 --tag，不要覆盖默认模式的统计')
    ap.add_argument('--tag', default='', help='产物文件名后缀（如 _xl）：raw_unigram<tag>.pkl / ngrams_<rule><tag>.npz')
    a = ap.parse_args()
    W = a.workers
    attach = not a.no_attach_space
    os.makedirs(C.RESULTS, exist_ok=True)
    sources = C.stats_sources()
    shards = {s: C.stat_shards(s) for s in sources}
    for s in sources:
        assert shards[s], s
    summary = {'workers': W, 'attach_space': attach, 'wide_letters': a.wide_letters, 'tag': a.tag}
    raw_p = os.path.join(C.RESULTS, 'raw_unigram%s.pkl' % a.tag)
    t0 = time.time()

    # ---------------- pass 1: raw unigram ----------------
    if a.skip_raw and os.path.exists(raw_p):
        raw = pickle.load(open(raw_p, 'rb'))
    else:
        tasks = [(s, p, 0) for s in sources for p in shards[s]]
        counts = {s: Counter() for s in sources}
        chars = Counter()
        ntok = Counter()
        with Pool(W, initializer=ST._init, initargs=((), True, None, a.rule, False, None, None, attach, a.wide_letters)) as pool:
            for i, (s, cnt, ch, nt) in enumerate(pool.imap_unordered(ST.w_raw, tasks), 1):
                counts[s].update(cnt)
                chars[s] += ch
                ntok[s] += nt
                if i % 40 == 0 or i == len(tasks):
                    print('  raw %d/%d shards  %.0fs' % (i, len(tasks), time.time() - t0), flush=True)
        raw = {'counts': counts, 'chars': dict(chars), 'tokens': dict(ntok)}
        pickle.dump(raw, open(raw_p, 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
    counts, chars = raw['counts'], raw['chars']
    summary['raw'] = {s: {'chars': chars[s], 'tokens': raw['tokens'][s], 'distinct': len(counts[s]),
                          'chars_per_token': chars[s] / max(1, raw['tokens'][s])} for s in sources}
    print('raw unigram done: %.0fs' % (time.time() - t0), flush=True)
    for s in sources:
        print('  %-10s chars %11d  tokens %10d  distinct %8d  %.3f 字/token' % (
            s, chars[s], raw['tokens'][s], len(counts[s]), summary['raw'][s]['chars_per_token']))

    # ---------------- tid 表 ----------------
    # 每个来源取它在各套权重预设里最大的那个权重：中文、英文、代码、其它语言的词都要能进短语候选
    wts = {s: max([C.DEFAULT_WEIGHTS.get(s, 0.0)] + [p.get(s, 0.0) for p in C.WEIGHT_PRESETS.values()]) for s in sources}
    score = Counter()
    for s in sources:
        w = wts.get(s, 0.0) / chars[s]
        if w <= 0:
            continue
        for t, c in counts[s].items():
            score[t] += w * c
    tid_list = [t for t, _ in score.most_common(TOP_TID)]
    assert len(set(tid_list)) == len(tid_list)
    # tid 表按规则另存一份（tid_list_<rule>.json）：不同规则的 n-gram 表各自配各自的 tid 表，之后可以并行构建
    for fn in ('tid_list%s.json' % a.tag, 'tid_list_%s%s.json' % (a.rule, a.tag)):
        json.dump(tid_list, open(os.path.join(C.RESULTS, fn), 'w', encoding='utf-8'), ensure_ascii=False)
    tset = set(tid_list)
    summary['tid_cover'] = {s: sum(c for t, c in counts[s].items() if t in tset) / max(1, raw['tokens'][s]) for s in sources}
    print('tid table: %d tokens; coverage %s' % (len(tid_list), {k: round(v, 4) for k, v in summary['tid_cover'].items()}), flush=True)

    # ---------------- pass 2: n-grams ----------------
    tasks = []
    for s in sources:
        cap = NGRAM_CAP.get(s, 40e6 if s == 'lat' else 8e6)      # 多语言版新来源：拉丁语系总量大，其余每种 800 万 token
        per = cap / len(shards[s]) if cap else 0
        tasks += [(s, p, per) for p in shards[s]]
    K = {2: [], 3: [], 4: [], 5: []}
    Cn = {2: [], 3: [], 4: [], 5: []}
    ng_tok = Counter()
    with Pool(W, initializer=ST._init, initargs=((), True, tid_list, a.rule, False, None, None, attach, a.wide_letters)) as pool:
        for i, (s, k2, c2, k3, c3, k4, c4, k5, c5, ch, nt) in enumerate(pool.imap_unordered(ST.w_ngrams, tasks), 1):
            K[2].append(k2), Cn[2].append(c2)
            K[3].append(k3), Cn[3].append(c3)
            K[4].append(k4), Cn[4].append(c4)
            K[5].append(k5), Cn[5].append(c5)
            ng_tok[s] += nt
            if i % 40 == 0 or i == len(tasks):
                print('  ngram %d/%d shards  %.0fs' % (i, len(tasks), time.time() - t0), flush=True)
    out = {}
    summary['ngram_tokens'] = dict(ng_tok)
    summary['rule'] = a.rule
    for n in (2, 3, 4, 5):
        k, c = reduce_tables(K[n], Cn[n])
        out['k%d' % n], out['c%d' % n] = k, c
        summary['ngram_distinct_%d' % n] = int(len(k))
        print('  %d-gram: %d distinct%s' % (n, len(k), '（5–8 token 纯空白串）' if n == 5 else ''), flush=True)
        del K[n], Cn[n]
    # 空白 token 表：与 worker 的 _init 相同的规则重新生成（前 7 个空白 token）
    ws_tokens = [t for t in tid_list if t.isspace()][:7]
    for fn in ('ws_tokens%s.json' % a.tag, 'ws_tokens_%s%s.json' % (a.rule, a.tag)):
        json.dump(ws_tokens, open(os.path.join(C.RESULTS, fn), 'w', encoding='utf-8'), ensure_ascii=False)
    np.savez(os.path.join(C.RESULTS, 'ngrams_%s%s.npz' % (a.rule, a.tag)), **out)
    summary['seconds'] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(C.RESULTS, 's03_summary_%s%s.json' % (a.rule, a.tag)), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('DONE %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
