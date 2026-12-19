# -*- coding: utf-8 -*-
"""s03b_learn_subwords.py — 学习子词表：在"残差词"（统计语料里总频次 < min-count 的未登录词）上训练 BPE。

只用残差词的*类型*（每个一行）：目的是让子词能泛化到没见过的词，而不是复现高频词（高频词本来就会进头部/2 码区）。
按文字分表：
    ascii  ASCII 字母段（英文词 + 代码标识符 + 其它语言里的纯 ASCII 词，先做标识符切分再取字母段）
    latin  含非 ASCII 拉丁字母的整词（señor、Straße、ça）
    cyr    西里尔整词
    宽模式（--wide-letters，多语言版）下其余文字各一张表，名字是 Unicode Script 的缩写：arab、deva、kana、hang、thai……
产物：results/subwords<tag>.json → {"tables": {script: [...]}, ...}（子词按 BPE 合并顺序）
用法：  .venv\\Scripts\\python.exe scripts\\s03b_learn_subwords.py [--size 12000] [--latin-size 8000] [--cyr-size 6000] [--min-count 3]
       多语言版：…… --tag _xl --wide-letters --latin-size 12000 --ml-size 2500
"""
import argparse
import collections
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.subword import script_of, split_word, SubwordSet, Subwords  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
# 这些文字不用空格分词（泰文、老挝文、假名）或空格不是词边界（高棉文、缅甸文；藏文用 U+0F0B 分隔音节），
# 不加"带前导空格的首子词"；其余文字（阿拉伯文、天城文、谚文……）的词和拉丁词一样贴空格，所以要加。
NO_SPACE_SCRIPTS = {'thai', 'laoo', 'kana', 'khmr', 'mymr', 'tibt'}


def learn(parts, size, tmp):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    parts = sorted(parts)
    # BPE 先把语料里出现过的全部单字符放进词表，再做合并。字母表很大的文字（谚文音节：常用就有两千多个）
    # 目标大小比字母表还小时一个合并都做不了，所以目标大小至少取"字母表 + size"
    alphabet = len(set(''.join(parts)))
    size = max(size, alphabet + size)
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train([tmp], trainers.BpeTrainer(vocab_size=size, show_progress=False))
    v = tok.get_vocab()
    return sorted((s for s in v if len(s) >= 2), key=lambda s: v[s])


def sp_pieces(table, first_words, n, tmp):
    """给最常见的首子词各加一条带空格的版本（' وال'、' dé'）：未登录的词前面几乎都有一个空格，而词是连空格一起做贪心匹配的。"""
    sw0 = Subwords(table)
    pref = collections.Counter()
    for w in first_words:
        q = sw0.split(w)[0]
        for l in range(2, len(q) + 1):
            if q[:l] in sw0.set:
                pref[q[:l]] += 1
    return sorted(' ' + q for q, _ in pref.most_common(n)), pref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=12000, help='ASCII BPE 词表大小（≈ 子词条数 + 字母表）')
    ap.add_argument('--latin-size', type=int, default=8000, help='拉丁扩展 BPE 词表大小')
    ap.add_argument('--cyr-size', type=int, default=6000, help='西里尔 BPE 词表大小')
    ap.add_argument('--ml-size', type=int, default=2500, help='宽模式下其余每种文字的 BPE 词表大小')
    ap.add_argument('--min-count', type=int, default=3, help='残差词：总频次 < min-count')
    ap.add_argument('--sp-size', type=int, default=1000, help='带前导空格的首子词条数（\' wh\'、\' re\'……），0 = 不加')
    ap.add_argument('--ml-sp', type=int, default=300, help='宽模式下其余每种文字带前导空格的首子词条数')
    ap.add_argument('--tag', default='', help='读写带后缀的文件：raw_unigram<tag>.pkl / subwords<tag>.json（多语言版用 _xl）')
    ap.add_argument('--wide-letters', action='store_true', help='宽模式：其余文字也学子词表、组合符号算作词的一部分')
    ap.add_argument('--ascii-exclude', default='',
                    help='学 ASCII 子词表时排除这些来源（逗号分隔；多语言版用 lat：拉丁语系 240 万个纯 ASCII 残差词会把表带偏，代码和英文反而变差）')
    ap.add_argument('--out', default='', help='输出文件（默认 results/subwords<tag>.json）')
    a = ap.parse_args()
    wide = a.wide_letters
    ascii_skip = {x for x in a.ascii_exclude.split(',') if x}
    raw = pickle.load(open(os.path.join(C.RESULTS, 'raw_unigram%s.pkl' % a.tag), 'rb'))
    tot = collections.Counter()
    for s, c in raw['counts'].items():
        tot.update(c)
    ascii_parts, words = set(), collections.defaultdict(set)   # words[script] = 该文字的残差词集合
    first = collections.Counter()                           # 残差词首段的前缀子词（给"带空格的首子词"用）
    n_types = collections.Counter()
    n_src = collections.defaultdict(collections.Counter)     # 各来源的残差词类型数（按文字）
    for s, c in raw['counts'].items():
        for t, n in c.items():
            if n < a.min_count:
                n_src[script_of(t, wide)][s] += 1
    keep_ascii = None                        # --ascii-exclude：只出现在被排除来源里的 ASCII 残差词不进 ASCII 子词表
    if ascii_skip:
        keep_ascii = set()
        for s, c in raw['counts'].items():
            if s in ascii_skip:
                continue
            for t, n in c.items():
                if n < a.min_count and t.isascii():
                    keep_ascii.add(t)
    for t, n in tot.items():
        if n >= a.min_count:
            continue
        sc = script_of(t, wide)
        w = t[1:] if t[:1] == ' ' else t
        n_types[sc] += 1
        if sc == 'ascii':
            if keep_ascii is not None and t not in keep_ascii:
                continue                     # 只出现在被排除来源里的 ASCII 词：不参与 ASCII 子词表
            parts = split_word(w)
            for p in parts:
                if len(p) >= 2 and p[0].isalpha() and p.isascii():
                    ascii_parts.add(p)
            if len(parts[0]) >= 2 and parts[0][0].isalpha() and parts[0].isascii():
                first[parts[0]] += 1
        elif sc not in (None, 'ascii'):
            words[sc].add(w)
    os.makedirs(C.DATA, exist_ok=True)
    tmp = os.path.join(C.DATA, 'subword_train%s.txt' % a.tag)
    tables = {}
    sizes = {'latin': a.latin_size, 'cyr': a.cyr_size}
    print('残差词：%s；ASCII 字母段 %d，其余文字 %s' % (dict(n_types), len(ascii_parts), {k: len(v) for k, v in words.items()}), flush=True)
    for sc in n_src:
        print('  %-6s 各来源残差词类型：%s' % (sc, {s: n for s, n in n_src[sc].most_common(12)}))
    if ascii_parts:
        tables['ascii'] = learn(ascii_parts, a.size, tmp)
        print('ASCII 子词表 %d 条；前 60：%s' % (len(tables['ascii']), ' | '.join(tables['ascii'][:60])))
        print('   长度分布：', sorted(collections.Counter(len(p) for p in tables['ascii']).items()))
        if a.sp_size:
            # 未登录的词前面几乎都有一个空格；BPE 把它并进第一个 token（' wh'ales）。这里给最常见的前缀子词各加一条
            # 带空格的版本（' wh'、' re'、' un'……），编码时首段连空格一起做贪心匹配，空格就不再单独占 1 码。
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
    for sc in sorted(words):
        ws = words[sc]
        size = sizes.get(sc, a.ml_size)
        if len(ws) < (2000 if sc in sizes else 800):
            continue
        tables[sc] = learn(ws, size, tmp)
        n_sp = 0
        # 默认模式只有拉丁表加带空格首子词（与已发布的产物保持一致）；宽模式下西里尔和其余文字也加
        if sc not in NO_SPACE_SCRIPTS and (wide or sc == 'latin'):
            sp, pref = sp_pieces(tables[sc], ws, a.ml_sp if sc not in sizes else a.sp_size // 2, tmp)
            tables[sc] = tables[sc] + sp
            n_sp = len(sp)
        print('%-6s 子词表 %d 条（+ 带空格首子词 %d）；前 40：%s' % (sc, len(tables[sc]) - n_sp, n_sp, ' | '.join(tables[sc][:40])), flush=True)
    os.remove(tmp)
    json.dump({'size': a.size, 'latin_size': a.latin_size, 'cyr_size': a.cyr_size, 'ml_size': a.ml_size, 'min_count': a.min_count,
               'wide_letters': wide, 'n_types': dict(n_types), 'tables': tables},
              open(a.out or os.path.join(C.RESULTS, 'subwords%s.json' % a.tag), 'w', encoding='utf-8'), ensure_ascii=False)
    print('子词表 → %s' % (a.out or os.path.join(C.RESULTS, 'subwords%s.json' % a.tag)))
    sw = SubwordSet(tables, wide)
    print('样例切分：')
    for w in ['resighted', 'tarinfo', 'IPv4Network', 'srcStride', 'counterintuitively', '564997280', 'self.traverse',
              'woocommerce-summary', 'mdl-color-text', 'hyperparameter', 'transcendencia', 'desconocidas', 'wunderschönen',
              'démonstration', 'señor', 'Приветствие', 'достопримечательность',
              ' whales', ' undisclosed', ' getName', ' IPv4Network', ' 564997280', ' café', ' señor', 'Привет мир'] + (
             ['مرحبا بكم', 'हिन्दी', 'のテキストです', '한국어 텍스트', 'ภาษาไทย', ' και', ' הוא', ' アプリ', ' 한국어'] if wide else []):
        print('   %-24s → %s' % (w, ' | '.join(sw.split_unknown(w))))


if __name__ == '__main__':
    main()
