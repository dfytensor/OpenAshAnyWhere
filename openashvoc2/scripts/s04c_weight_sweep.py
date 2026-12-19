# -*- coding: utf-8 -*-
"""s04c_weight_sweep.py — 快速试权重：复用 s04 存下来的单元频次（--dump-units），每套权重只重做"词表分配"
（不重新统计语料），在小样本留出集上估算 bytes/token 和相对 o200k 的余量，挑出最短板最高的那套。

为什么能这样试：单元频次由"回并集合 + 子词切分"决定，对权重只有弱依赖（权重变了，回并集合会跟着小改），
所以 sweep 的数字是近似值；选定权重后再用 s04 完整迭代一遍就是最终产物。

留出集抽样是"整个集合上等间隔取若干篇"；xlang 额外按语言（德/西/法/意/葡/英）拆开，余量按"每个留出集 + 每种语言"取最小，
避免总量赢了、某种语言却输给 o200k。

用法：
  .venv\\Scripts\\python.exe scripts\\s04_build_vocab.py ... --dump-units            # 先得到 results/units_<name>.pkl
  .venv\\Scripts\\python.exe scripts\\s04c_weight_sweep.py --units units_u16_ml.pkl --vmax 65536 \
        [--base multilingual] [--vary xlang 0.10,0.14] [--grid '[{"tag":..,"weights":{..}}]' | --grid grid.json]
"""
import argparse
import json
import math
import os
import pickle
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2 import vocab_build as VB  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
LANG_HINTS = [
    ('de', [' der ', ' die ', ' und ', ' ich ', ' nicht ', ' das ', ' mit ', ' auf ', ' für ', ' über ']),
    ('fr', [' les ', ' des ', ' est ', ' que ', ' dans ', ' pour ', ' sur ', ' avec ', ' plus ', ' être ']),
    ('es', [' los ', ' por ', ' con ', ' para ', ' una ', ' del ', ' más ', ' como ', ' pero ', ' desde ']),
    ('it', [' gli ', ' della ', ' che ', ' nel ', ' per ', ' con ', ' una ', ' sono ', ' anche ', ' questo ']),
    ('pt', [' não ', ' dos ', ' uma ', ' para ', ' com ', ' mais ', ' pelo ', ' pela ', ' até ', ' após ']),
]


def lang_of(t):
    """粗略判断 xlang 留出集里一篇文本的语言（关键词计数；只是给 sweep 分组用）。"""
    low = ' ' + re.sub(r'[^0-9A-Za-zÀ-ÿ]+', ' ', t).lower() + ' '
    best, bs = 'en', 0
    for name, ws in LANG_HINTS:
        sc = sum(low.count(w) for w in ws)
        if sc > bs:
            best, bs = name, sc
    return best


def sample_docs(min_chars=600_000, max_docs=400):
    """每个留出集均匀抽样：按字符预算算出要取几篇，再在整个留出集上等间隔取（开头几篇往往同主题/同语言，不代表性）。
    返回 (每个留出集的文档, 按语言拆开的子集)。"""
    docs, groups = {}, {}
    for s in C.eval_sets():
        ds = C.read_docs(C.eval_path(s))
        if not ds:
            docs[s] = []
            continue
        avg = sum(len(d) for d in ds) / len(ds)
        k = max(1, min(len(ds), max_docs, int(math.ceil(min_chars / max(1.0, avg)))))
        if k >= len(ds):
            picked = list(ds)
        else:
            idx = sorted({int(round(i * (len(ds) - 1) / (k - 1))) for i in range(k)}) if k > 1 else [0]
            picked = [ds[i] for i in idx]
        docs[s] = picked
        if s == 'xlang':
            g = groups.setdefault(s, {})
            for d in picked:
                g.setdefault(lang_of(d), []).append(d)
    return docs, groups


def measure(encode, docs, groups):
    """{key: bytes/token}；key 是留出集名，或 'xlang:de' 这种按语言拆开的子集；'_zh' = 中文混合。"""
    r = {}

    def bt(ds):
        nb = sum(len(d.encode('utf-8')) for d in ds)
        nt = sum(len(encode(d)) for d in ds)
        return nb / max(1, nt)

    for s, ds in docs.items():
        r[s] = bt(ds)
    for s, g in groups.items():
        for lang, ds in g.items():
            r['%s:%s' % (s, lang)] = bt(ds)
    zb = sum(len(d.encode('utf-8')) for s, ds in docs.items() if s.startswith('zh') or s == 'mm_tail' for d in ds)
    zt = sum(len(encode(d)) for s, ds in docs.items() if s.startswith('zh') or s == 'mm_tail' for d in ds)
    r['_zh'] = zb / max(1, zt)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', required=True, help='results/units_<name>.pkl（s04 --dump-units 的产物）')
    ap.add_argument('--vmax', type=int, required=True)
    ap.add_argument('--rule', default='r4')
    ap.add_argument('--base', default='', help='基准权重预设名（default/bilingual/multilingual）或 JSON；默认用存档里的权重')
    ap.add_argument('--vary', nargs=2, action='append', default=[], metavar=('SOURCE', 'V1,V2,...'),
                    help='把某个来源的权重设成这些值，其余来源按原比例缩放')
    ap.add_argument('--grid', default='', help='JSON 数组：[{"tag": "...", "weights": {...}}, ...]（字符串或文件路径）')
    ap.add_argument('--force-subwords', default='all', help='none / auto / all')
    ap.add_argument('--force-scripts', default='', help='强制哪些子词表（逗号分隔）；默认 ascii，权重里有 xlang 加 latin，有 ru 加 cyr')
    ap.add_argument('--min-chars', type=int, default=600_000, help='每个留出集取多少字符做小样本')
    ap.add_argument('--out', default=os.path.join(C.RESULTS, 'weight_sweep.json'))
    a = ap.parse_args()

    import s04_build_vocab as S4
    from openashvoc2.tokenizer import OpenASHVoc2
    import tiktoken
    tk = tiktoken.get_encoding('o200k_base')
    U = pickle.load(open(os.path.join(C.RESULTS, a.units), 'rb'))
    counts, chars, pieces = U['counts'], U['chars'], U['pieces']
    base = (C.preset_weights(a.base) if (a.base == 'default' or a.base in C.WEIGHT_PRESETS)
            else (json.loads(a.base) if a.base else dict(U['weights'])))
    fs_fixed = [x for x in a.force_scripts.split(',') if x]
    grid = []
    if a.grid:
        g = json.loads(a.grid if a.grid.strip().startswith('[') else open(a.grid, encoding='utf-8').read())
        grid += [(x.get('tag', 'g%d' % i), x['weights']) for i, x in enumerate(g)]
    if not grid:
        grid.append(('base', dict(base)))
        for src, vals in a.vary:
            for v in [float(x) for x in vals.split(',')]:
                w = dict(base)
                rest = sum(val for k, val in base.items() if k != src)
                for k in w:
                    if k != src:
                        w[k] = w[k] * (1.0 - v) / rest
                w[src] = v
                grid.append(('%s=%.3g' % (src, v), w))
    docs, groups = sample_docs(a.min_chars)
    ref = measure(tk.encode, docs, groups)
    sets = [k for k in ref if not k.startswith('_') and ':' not in k]
    langs = [k for k in ref if ':' in k]
    keys = sets + langs
    print('样本：%s' % {s: len(ds) for s, ds in docs.items()})
    if langs:
        print('xlang 按语言：%s 篇' % {k.split(':')[1]: len(groups['xlang'][k.split(':')[1]]) for k in langs})
    print('o200k 在同一样本上：%s  中文混合 %.3f' % ({k: round(ref[k], 3) for k in keys}, ref['_zh']))
    t0 = time.time()
    cand = S4.load_candidates(a.rule)
    merge_seqs = {p: v[0] for p, v in cand.items()}
    print('短语候选 %d  (%.0fs)' % (len(cand), time.time() - t0), flush=True)
    legacy = VB.legacy_vocab()
    special = VB.legacy_specials()
    out_dir0 = os.path.join(C.ARTIFACTS, '_sweep')
    results = []
    for tag, w in grid:
        t0 = time.time()
        d = os.path.join(out_dir0, re.sub(r'[^\w]+', '_', tag))
        fs = fs_fixed or [sc for sc in ('ascii', 'latin', 'cyr') if sc in (pieces or {}) and
                          (sc == 'ascii' or w.get('xlang' if sc == 'latin' else 'ru', 0) > 0)]
        meta = VB.build_vocab(counts, w, chars, legacy, special, d, a.vmax, merge_seqs=merge_seqs, label='sweep %s' % tag,
                              a_step=128, subwords=pieces, force_scripts=fs, force_subwords=a.force_subwords,
                              attach_space=U.get('attach', True), verbose=False)['meta']
        voc = OpenASHVoc2(d)
        r = measure(voc.encode, docs, groups)
        margins = {k: r[k] / ref[k] - 1 for k in keys}
        mm = min(margins.values())
        worst = min(margins, key=margins.get)
        results.append({'tag': tag, 'weights': w, 'bytes_per_token': r, 'o200k': {k: ref[k] for k in keys}, 'margin': margins,
                        'min_margin': mm, 'worst': worst, 'H': meta['H'], 'a': meta['a'], 'n_forced': meta['n_forced']})
        print('%-14s H=%6d | %s | 中文混合 %.3f' % (
            tag, meta['H'], ' '.join('%s %.3f(%+.1f%%)' % (s, r[s], 100 * margins[s]) for s in sets), r['_zh']), flush=True)
        if langs:
            print('%-14s   xlang 按语言: %s' % ('', ' '.join('%s %.3f(%+.1f%%)' % (k.split(':')[1], r[k], 100 * margins[k]) for k in langs)))
        print('%-14s   最小板 %+.1f%% (%s)  (%.0fs)' % ('', 100 * mm, worst, time.time() - t0), flush=True)
        json.dump(results, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    best = max(results, key=lambda x: x['min_margin'])
    print('\n最短板最高：%s  最小板 %+.1f%%\n权重 %s' % (best['tag'], 100 * best['min_margin'], json.dumps(best['weights'])))


if __name__ == '__main__':
    main()
