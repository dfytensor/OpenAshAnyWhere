# -*- coding: utf-8 -*-
"""s09b_public_report.py — 把 results/public_bench.json 整理成 results/public_bench.md（Tokka-Bench 口径的公开基准结果）。

摘录没对上的语言单列出来、不计入统计。目前只有安加语 anp-Deva：Tokka-Bench 公布的那一行是它取数失败后用的占位文本
（"Sample text for … "），不是真实语料 —— 这种语言的第一个 parquet 多一列 wordlist_ratio，datasets 流式读取报 CastError，
load_real_sample_text 捕获后退回占位文本。我们的样本是真实语料，所以对不上。
用法：  .venv\\Scripts\\python.exe scripts\\s09_public_bench.py report
"""
import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

REF_TOKENIZERS = ['gpt-oss', 'Qwen3', 'Kimi K2', 'Gemma 3', 'Llama 3.1', 'GPT-4', 'GPT-2']
VOCAB = {'gpt-oss': 200, 'Qwen3': 152, 'Kimi K2': 164, 'Gemma 3': 262, 'Llama 3.1': 128, 'GPT-4': 100, 'GPT-2': 50}   # 千 id（取整）


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def placeholder_langs(keys):
    """Tokka-Bench 公布的结果里，样例原文就是占位文本（取数失败后的回退）的语言。"""
    p = os.path.join(C.DATA, 'ext', 'tokka-bench', 'data', 'results', 'gpt-oss.json')
    if not os.path.exists(p):
        return set()
    langs = json.load(open(p, encoding='utf-8')).get('languages', {})
    return {k for k in keys if 'Sample text for ' in ((langs.get(k) or {}).get('sample') or {}).get('text', '')}


def main():
    all_rows = json.load(open(os.path.join(C.RESULTS, 'public_bench.json'), encoding='utf-8'))
    ok_rows = [r for r in all_rows if r['ref'] and all(v['excerpt_hit'] for v in r['ref'].values())]
    bad = [r for r in all_rows if r not in ok_rows]
    rows = ok_rows
    ours_names = [k for k in rows[0]['bpt'] if '(repro)' not in k]
    n = len(rows)
    diffs = [abs(r['bpt']['o200k (reproduced)'] - r['ref']['gpt-oss']['published']) for r in rows if 'gpt-oss' in r['ref']]
    out = []
    out.append('# 公开基准结果（Tokka-Bench 口径）\n')
    out.append('数据与口径照搬 [Tokka-Bench](https://github.com/bgub/tokka-bench)（arXiv 2610.08794）：FineWeb-2 按规模排前 %d 的自然语言加 FineWeb 英文，'
               '每种语言从 train split 开头取 2 MiB，算 bytes/token；对照它已公布的 7 个分词器的逐语言结果。'
               'StarCoder（代码语言）需要授权下载，这里没有跑。脚本：`scripts/s09_public_bench.py`（取样 + 评测）、`scripts/s09b_public_report.py`（本表）。\n'
               % (len(all_rows) - 1))
    ph = placeholder_langs([r['key'] for r in bad])
    notes = ['%s %s（%s）' % (r['key'], r['name'], 'Tokka-Bench 公布的这一行是它取数失败后的占位文本，不是真实语料' if r['key'] in ph else '样本不同')
             for r in bad]
    out.append('**样本复现自检**：取到 %d 种语言的样本，其中 %d 种 7 个分词器公布的 300 字节原文摘录都出现在我们样本的同一字节位置（下面的统计只算这些）；'
               '用 tiktoken o200k 在这些样本上重算，和它公布的 gpt-oss 数字最大相差 %.4f bytes/token。%s\n' % (
                   len(all_rows), n, max(diffs) if diffs else 0.0,
                   ('摘录没对上、不计入的：%s。' % '、'.join(notes)) if bad else ''))
    out.append('## 总览（%d 种语言，每种 2 MiB）\n' % n)
    out.append('| 我们的产物 | id 数 | 赢 gpt-oss | 赢 Qwen3 | 赢 Kimi K2 | 赢 7 个里最好的 | 名次分布（1 = 最好） | 几何平均：相对 gpt-oss | 相对最好的 |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    for name in ours_names:
        vals = [r['bpt'][name] for r in rows]
        w = {t: sum(1 for r, v in zip(rows, vals) if t in r['ref'] and v > r['ref'][t]['published']) for t in REF_TOKENIZERS}
        best = [max(r['ref'][t]['published'] for t in REF_TOKENIZERS if t in r['ref']) for r in rows]
        wb = sum(1 for v, b in zip(vals, best) if v > b)
        ranks = Counter(1 + sum(1 for t in REF_TOKENIZERS if t in r['ref'] and r['ref'][t]['published'] > v) for r, v in zip(rows, vals))
        mp = os.path.join(C.ARTIFACTS, name, 'meta.json')
        vid = format(json.load(open(mp, encoding='utf-8'))['V'] if os.path.exists(mp) else {'o200k (reproduced)': 200019}.get(name, 0), ',')
        out.append('| %s | %s | %d / %d | %d / %d | %d / %d | **%d / %d** | %s | %+.1f%% | %+.1f%% |' % (
            name, vid, w['gpt-oss'], n, w['Qwen3'], n, w['Kimi K2'], n, wb, n,
            ', '.join('第 %d 名 %d 种' % (k, ranks[k]) for k in sorted(ranks) if ranks[k]),
            100 * (gmean([v / r['ref']['gpt-oss']['published'] for v, r in zip(vals, rows)]) - 1),
            100 * (gmean([v / b for v, b in zip(vals, best)]) - 1)))
    out.append('')
    out.append('## 按文字分组（我们的 bytes/token ÷ 7 个里最好的，几何平均）\n')
    out.append('| 文字 | 语言数 | ' + ' | '.join(ours_names) + ' |')
    out.append('|---|---|' + '---|' * len(ours_names))
    groups = defaultdict(list)
    for r in rows:
        groups[r['script']].append(r)
    for sc, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        best = [max(r['ref'][t]['published'] for t in REF_TOKENIZERS if t in r['ref']) for r in rs]
        cells = ['%+.1f%%' % (100 * (gmean([r['bpt'][name] / b for r, b in zip(rs, best)]) - 1)) for name in ours_names]
        out.append('| %s | %d | ' % (sc, len(rs)) + ' | '.join(cells) + ' |')
    out.append('')
    out.append('## 前 30 大语言加英文（bytes/token；最后一列是 v131072_ml 相对 7 个里最好的）\n')
    out.append('| 语言 | 文字 | ' + ' | '.join('%s（%dk）' % (t, VOCAB[t]) for t in REF_TOKENIZERS) + ' | ' + ' | '.join(ours_names)
               + ' | 最好的 | v131072_ml / 最好 |')
    out.append('|---|---|' + '---|' * (len(REF_TOKENIZERS) + len(ours_names) + 2))
    main_name = 'v131072_ml' if 'v131072_ml' in ours_names else ours_names[-1]
    for r in rows[:31]:
        pub = {t: r['ref'][t]['published'] for t in REF_TOKENIZERS if t in r['ref']}
        bt = max(pub, key=pub.get)
        out.append('| %s | %s | ' % (r['name'], r['script']) + ' | '.join('%.3f' % pub[t] for t in REF_TOKENIZERS) + ' | '
                   + ' | '.join('%.3f' % r['bpt'][x] for x in ours_names) + ' | %s %.3f | %+.1f%% |' % (
                       bt, pub[bt], 100 * (r['bpt'][main_name] / pub[bt] - 1)))
    out.append('')
    out.append('## 逐语言（按 %s 相对 7 个里最好的从高到低；bytes/token）\n' % main_name)
    out.append('| 语言 | 文字 | ' + ' | '.join('%s' % t for t in REF_TOKENIZERS) + ' | ' + ' | '.join(ours_names)
               + ' | 最好的 | ' + ' | '.join('%s/最好' % x for x in ours_names) + ' |')
    out.append('|---|---|' + '---|' * (len(REF_TOKENIZERS) + 2 * len(ours_names) + 1))

    def key(r):
        return r['bpt'][main_name] / max(r['ref'][t]['published'] for t in REF_TOKENIZERS if t in r['ref'])
    for r in sorted(rows, key=key, reverse=True):
        pub = {t: r['ref'][t]['published'] for t in REF_TOKENIZERS if t in r['ref']}
        bt = max(pub, key=pub.get)
        best = pub[bt]
        out.append('| %s | %s | ' % (r['name'], r['script']) + ' | '.join('%.3f' % pub[t] for t in REF_TOKENIZERS) + ' | '
                   + ' | '.join('%.3f' % r['bpt'][x] for x in ours_names) + ' | %s %.3f | ' % (bt, best)
                   + ' | '.join('%+.1f%%' % (100 * (r['bpt'][x] / best - 1)) for x in ours_names) + ' |')
    out.append('')
    open(os.path.join(C.RESULTS, 'public_bench.md'), 'w', encoding='utf-8').write('\n'.join(out))
    print('\n'.join(out[:14]))
    print('saved results/public_bench.md')


if __name__ == '__main__':
    main()
