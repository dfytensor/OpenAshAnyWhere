# -*- coding: utf-8 -*-
"""s01b_add_xlang.py — 给统计语料补一个 xlang 来源（德/西/法/意/葡），让这些语言的高频词也能进头部。

数据：critical_tokenization/corpus_cache/crosslang/{de,es,fr,it,pt,ru}.txt 的第 30 万字符之后的部分
     （前 30 万字符是留出集 eval_xlang，零重叠；ru 全文不足 30 万字符，只在留出集里出现）。
用法：  .venv\\Scripts\\python.exe scripts\\s01b_add_xlang.py [--workers 16]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--skip', type=int, default=300000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    cache = os.path.join(C.REPO, 'critical_tokenization', 'corpus_cache', 'crosslang')
    docs, per = [], {}
    for lang in ('de', 'es', 'fr', 'it', 'pt', 'ru'):
        p = os.path.join(cache, lang + '.txt')
        if not os.path.exists(p):
            continue
        t = C.read_text_any(p)
        rest = t[a.skip:]
        n = 0
        for i in range(0, len(rest), 2000):
            d = rest[i:i + 2000]
            if d.strip():
                docs.append(d)
                n += len(d)
        per[lang] = n
    man_p = os.path.join(C.DATA, 'manifest.json')
    man = json.load(open(man_p, encoding='utf-8'))
    d = os.path.join(C.DATA, 'stats', 'xlang')
    os.makedirs(d, exist_ok=True)
    for old in os.listdir(d):
        os.remove(os.path.join(d, old))
    for w in range(a.workers):
        C.write_jsonl(os.path.join(d, 'sh%02d.jsonl' % w), docs[w::a.workers])
    man['stats']['xlang'] = {'docs': len(docs), 'chars': sum(per.values()), 'shards': a.workers,
                             'note': 'crosslang %s chars after skip=%d: %s' % (list(per), a.skip, per)}
    json.dump(man, open(man_p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('xlang stats: %d docs, %d chars %s -> %d shards' % (len(docs), sum(per.values()), per, a.workers))


if __name__ == '__main__':
    main()
