# -*- coding: utf-8 -*-
"""show_tokens.py — 查看一段文本在 OpenASHVoc2 下的编码明细：单元 → 码型 → id。

用法：
  .venv\\Scripts\\python.exe scripts\\show_tokens.py --artifact u16 --text "您好，Transformer 模型！node.js 2024-01-01"
  .venv\\Scripts\\python.exe scripts\\show_tokens.py --artifact u16 --sample zh_ufw:3 --limit 80
  .venv\\Scripts\\python.exe scripts\\show_tokens.py --artifact u16 --sample code_repo:10 --limit 80
  .venv\\Scripts\\python.exe scripts\\show_tokens.py --artifact u16 --top          # 头部与回并集合概览
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def classify(voc, u):
    v = voc._enc.get(u)
    if v is None:
        ids = []
        voc._slow(u, ids)
        return '兜底', ids
    if v.__class__ is int:
        return '1码', [v]
    if v[0] < voc.ts_b:
        return 'via', list(v)
    if v[0] < voc.te_b:
        return '2码', list(v)
    return '3码', list(v)


def show(voc, text, limit):
    units = voc.seg.cut(text)
    cnt = Counter()
    ntok = 0
    print('文本 %d 字 → %d 单元 → %d token（%.3f 字/token，%.3f 字节/token）' % (
        len(text), len(units), len(voc.encode(text)), len(text) / max(1, len(voc.encode(text))),
        len(text.encode('utf-8')) / max(1, len(voc.encode(text)))))
    for u in units[:limit]:
        kind, ids = classify(voc, u)
        cnt[kind] += 1
        ntok += len(ids)
        print('  %-4s %-3d id  %-24r %s' % (kind, len(ids), u if len(repr(u)) <= 24 else repr(u)[:21] + '…', ids))
    if len(units) > limit:
        print('  … 还有 %d 个单元' % (len(units) - limit))


def top(voc):
    st = voc.stats()
    print(json.dumps(st, ensure_ascii=False))
    head = voc.head
    cat = Counter()
    for u in head:
        if len(u) == 1:
            cat['单字符'] += 1
        elif u.isspace():
            cat['空白串'] += 1
        elif u.startswith(' '):
            cat['前导空格短语'] += 1
        elif u.isascii():
            cat['ASCII 片段/词'] += 1
        else:
            cat['非 ASCII 多字符单元'] += 1
    print('头部 %d 条构成：%s' % (len(head), '，'.join('%s %d' % kv for kv in cat.most_common())))
    m = json.load(open(os.path.join(voc.path, 'merges.json'), encoding='utf-8'))
    print('回并集合 %d 条；样例：' % len(m))
    for seq in m[:5] + m[len(m) // 3:len(m) // 3 + 10] + m[-10:]:
        print('   ', seq)
    print('头部样例（id 顺序）:', ' | '.join(repr(u) for u in head[:60]))
    print('头部样例（中部）:', ' | '.join(repr(u) for u in head[len(head) // 2:len(head) // 2 + 60]))
    print('头部样例（末尾）:', ' | '.join(repr(u) for u in head[-60:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact', default='u16')
    ap.add_argument('--text', default='')
    ap.add_argument('--sample', default='', help='留出集名:文档下标，如 zh_ufw:3')
    ap.add_argument('--limit', type=int, default=120)
    ap.add_argument('--top', action='store_true')
    a = ap.parse_args()
    voc = OpenASHVoc2(os.path.join(C.ARTIFACTS, a.artifact))
    if a.top:
        top(voc)
        return
    if a.sample:
        s, i = a.sample.split(':')
        text = C.read_docs(C.eval_path(s))[int(i)]
        print('--- 样本 %s（%d 字）---' % (a.sample, len(text)))
        text = text[:3000]
    else:
        text = a.text
    show(voc, text, a.limit)


if __name__ == '__main__':
    main()
