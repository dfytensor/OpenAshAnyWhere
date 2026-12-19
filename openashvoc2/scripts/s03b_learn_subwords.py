# -*- coding: utf-8 -*-
"""s03b_learn_subwords.py — 学习子词表：在"残差词"（统计语料里总频次 < min-count 的未登录词）上训练 BPE。

只用残差词的*类型*（每个一行）：目的是让子词能泛化到没见过的词，而不是复现高频词（高频词本来就会进头部/2 码区）。
按文字分三张表：
    ascii  ASCII 字母段（英文词 + 代码标识符 + 其它语言里的纯 ASCII 词，先做标识符切分再取字母段）
    latin  含非 ASCII 拉丁字母的整词（señor、Straße、ça）
    cyr    西里尔整词
产物：results/subwords.json  → {"tables": {"ascii": [...], "latin": [...], "cyr": [...]}, ...}（子词按 BPE 合并顺序）
用法：  .venv\\Scripts\\python.exe scripts\\s03b_learn_subwords.py [--size 12000] [--latin-size 8000] [--cyr-size 6000] [--min-count 3]
"""
import argparse
import collections
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.subword import script_of, split_word, SubwordSet  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def learn(parts, size, tmp):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    parts = sorted(parts)
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train([tmp], trainers.BpeTrainer(vocab_size=size, show_progress=False))
    v = tok.get_vocab()
    return sorted((s for s in v if len(s) >= 2), key=lambda s: v[s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=12000, help='ASCII BPE 词表大小（≈ 子词条数 + 字母表）')
    ap.add_argument('--latin-size', type=int, default=8000, help='拉丁扩展 BPE 词表大小')
    ap.add_argument('--cyr-size', type=int, default=6000, help='西里尔 BPE 词表大小')
    ap.add_argument('--min-count', type=int, default=3, help='残差词：总频次 < min-count')
    ap.add_argument('--sp-size', type=int, default=1000, help='带前导空格的首子词条数（\' wh\'、\' re\'……），0 = 不加')
    ap.add_argument('--out', default=os.path.join(C.RESULTS, 'subwords.json'))
    a = ap.parse_args()
    raw = pickle.load(open(os.path.join(C.RESULTS, 'raw_unigram.pkl'), 'rb'))
    tot = collections.Counter()
    for s, c in raw['counts'].items():
        tot.update(c)
    ascii_parts, latin_words, cyr_words = set(), set(), set()
    first = collections.Counter()                           # 残差词首段的前缀子词（给"带空格的首子词"用）
    n_types = collections.Counter()
    n_src = collections.defaultdict(collections.Counter)     # 各来源的残差词类型数（按文字）
    for s, c in raw['counts'].items():
        for t, n in c.items():
            if n < a.min_count:
                n_src[script_of(t)][s] += 1
    for t, n in tot.items():
        if n >= a.min_count:
            continue
        sc = script_of(t)
        w = t[1:] if t[:1] == ' ' else t
        n_types[sc] += 1
        if sc == 'ascii':
            parts = split_word(w)
            for p in parts:
                if len(p) >= 2 and p[0].isalpha() and p.isascii():
                    ascii_parts.add(p)
            if len(parts[0]) >= 2 and parts[0][0].isalpha() and parts[0].isascii():
                first[parts[0]] += 1
        elif sc == 'latin':
            latin_words.add(w)
        elif sc == 'cyr':
            cyr_words.add(w)
    os.makedirs(C.DATA, exist_ok=True)
    tmp = os.path.join(C.DATA, 'subword_train.txt')
    tables = {}
    print('残差词：%s；ASCII 字母段 %d，拉丁扩展词 %d，西里尔词 %d' % (dict(n_types), len(ascii_parts), len(latin_words), len(cyr_words)))
    for sc in n_src:
        print('  %-6s 各来源残差词类型：%s' % (sc, {s: n for s, n in n_src[sc].most_common(12)}))
    if ascii_parts:
        tables['ascii'] = learn(ascii_parts, a.size, tmp)
        print('ASCII 子词表 %d 条；前 60：%s' % (len(tables['ascii']), ' | '.join(tables['ascii'][:60])))
        print('   长度分布：', sorted(collections.Counter(len(p) for p in tables['ascii']).items()))
        if a.sp_size:
            # 未登录的词前面几乎都有一个空格；BPE 把它并进第一个 token（' wh'ales）。这里给最常见的前缀子词各加一条
            # 带空格的版本（' wh'、' re'、' un'……），编码时首段连空格一起做贪心匹配，空格就不再单独占 1 码。
            from openashvoc2.subword import Subwords
            sw0 = Subwords(tables['ascii'])
            pref = collections.Counter()
            for p0, n in first.items():
                q = sw0.split(p0)[0]              # 首段贪心切出的第一个子词
                for l in range(2, len(q) + 1):
                    if q[:l] in sw0.set:
                        pref[q[:l]] += n
            sp = sorted(' ' + q for q, _ in pref.most_common(a.sp_size))
            tables['ascii'] = tables['ascii'] + sp
            print('   带前导空格的首子词 %d 条（覆盖残差词首段 %.1f%%）：%s' % (
                len(sp), 100 * sum(n for q, n in pref.most_common(a.sp_size)) / max(1, sum(first.values())),
                ' | '.join(repr(x) for x in [q for q, _ in pref.most_common(30)])))
    if len(latin_words) >= 2000:
        tables['latin'] = learn(latin_words, a.latin_size, tmp)
        if a.sp_size:
            # 拉丁扩展词同理：给最常见的首子词加带空格的版本（' wäh' + 'rend'、' après'），空格不再单独占 1 码
            from openashvoc2.subword import Subwords
            swl = Subwords(tables['latin'])
            prefl = collections.Counter()
            for w in latin_words:
                q = swl.split(w)[0]
                for l in range(2, len(q) + 1):
                    if q[:l] in swl.set:
                        prefl[q[:l]] += 1
            spl = sorted(' ' + q for q, _ in prefl.most_common(a.sp_size // 2))
            tables['latin'] = tables['latin'] + spl
            print('   拉丁扩展表里带前导空格的首子词 %d 条：%s' % (len(spl), ' | '.join(repr(q) for q, _ in prefl.most_common(30))))
        print('拉丁扩展子词表 %d 条；前 60：%s' % (len(tables['latin']), ' | '.join(tables['latin'][:60])))
    if len(cyr_words) >= 2000:
        tables['cyr'] = learn(cyr_words, a.cyr_size, tmp)
        print('西里尔子词表 %d 条；前 60：%s' % (len(tables['cyr']), ' | '.join(tables['cyr'][:60])))
    os.remove(tmp)
    json.dump({'size': a.size, 'latin_size': a.latin_size, 'cyr_size': a.cyr_size, 'min_count': a.min_count, 'n_types': dict(n_types),
               'tables': tables}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    print('子词表 → %s' % a.out)
    sw = SubwordSet(tables)
    print('样例切分：')
    for w in ['resighted', 'tarinfo', 'IPv4Network', 'srcStride', 'counterintuitively', '564997280', 'self.traverse',
              'woocommerce-summary', 'mdl-color-text', 'hyperparameter', 'transcendencia', 'desconocidas', 'wunderschönen',
              'démonstration', 'señor', 'Приветствие', 'достопримечательность',
              ' whales', ' undisclosed', ' getName', ' IPv4Network', ' 564997280', ' café', ' señor', 'Привет мир']:
        print('   %-24s → %s' % (w, ' | '.join(sw.split_unknown(w))))


if __name__ == '__main__':
    main()
