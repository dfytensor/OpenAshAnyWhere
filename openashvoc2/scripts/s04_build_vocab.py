# -*- coding: utf-8 -*-
"""s04_build_vocab.py — 统计阶段 2：短语候选 → 迭代（回并模拟 ↔ 词表分配）→ 各 profile 产物。

流程
  1. 由 s03 的 n-gram 表生成短语候选（原始节省 = 频次 × (token 数 − 1)），取前 K0 个作为初始回并集合 M0
  2. 迭代直到收敛：
        simulate(M, known)：用与编码器完全相同的 Segmenter(merges=M) 重新切统计语料，得到各来源的单元频次；
                           不在 known（上一轮频次 ≥ 3 的 ASCII 词/标识符）里的词按 标识符切分 + 子词 拆开计数
        build_vocab(counts)：在 vmax 预算下选 (a, b, H)，头部 = 节省最大的单元
        M' = 头部短语 + (≥3 token 且落在 2 码区的尾部短语)；M' == M 则收敛
  3. 默认 profile（u16 = 65,536）先收敛；其余 profile 从它的 M 出发再迭代
子词表：results/subwords.json（s03b_learn_subwords.py 学出来），随产物写入 artifacts/<name>/subwords.json。
切分口径与前导空格贴词由 s03 的统计决定（默认开启；--no-attach-space 仅作消融）。
用法：
  全语言权重（所有留出集超过 o200k）： --workers 24 --weights multilingual --suffix _ml --profiles 65536 --force-subwords all
  中文为主权重的一族：               --workers 24 --weights default --profiles 65536,23005,32768,6400,98304,131072 --force-subwords auto
  可选：[--rule r1|r2|r4] [--weights default|bilingual|multilingual|JSON] [--init-merges path] [--force-scripts ascii,latin,cyr]
        [--no-subwords] [--no-attach-space] [--dump-units]（存 results/units_<name>.pkl 给 s04c_weight_sweep.py 用）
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
from openashvoc2 import vocab_build as VB  # noqa: E402
from openashvoc2.subword import is_wordlike  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
MIN_COUNT = 20
K0 = 400000
PROFILES = [23005, 32768, 65536, 98304, 131072]
DEFAULT_PROFILE = 65536
T0 = time.time()


def profile_name(vmax):
    return {23005: 'legacy23k', 6400: 'v6400', 65536: 'u16'}.get(vmax, 'v%d' % vmax)


# 混合权重预设见 corpus.WEIGHT_PRESETS（balanced / bilingual / multilingual）
WEIGHT_PRESETS = C.WEIGHT_PRESETS


def known_set(counts, thr=3, wide=False):
    """已确认的词 / 标识符（上一轮频次 >= thr）：它们不拆子词，直接当单元。"""
    ks = set()
    for s, c in counts.items():
        for u, n in c.items():
            if n >= thr and is_wordlike(u, wide):
                ks.add(u)
    return ks


def rule_file(name, rule, tag=''):
    """s03 按规则另存的结果文件（tid_list_r4.json；带 tag 时是 tid_list_r4_xl.json）优先；没有 tag 时没有就用通用名（早期产物）。"""
    p = os.path.join(C.RESULTS, '%s_%s%s.json' % (name, rule, tag))
    return p if os.path.exists(p) or tag else os.path.join(C.RESULTS, '%s.json' % name)


def load_candidates(rule='r4', tag=''):
    z = np.load(os.path.join(C.RESULTS, 'ngrams_%s%s.npz' % (rule, tag)))
    tid = json.load(open(rule_file('tid_list', rule, tag), encoding='utf-8'))
    cand = {}
    sp = set(VB.legacy_specials())
    for n in (2, 3, 4):
        k, c = z['k%d' % n], z['c%d' % n]
        m = c >= MIN_COUNT
        k, c = k[m], c[m]
        cols = [(k >> 48) & 0xFFFF, (k >> 32) & 0xFFFF, (k >> 16) & 0xFFFF, k & 0xFFFF]
        for row, cnt in zip(zip(*[x.tolist() for x in cols]), c.tolist()):
            seq = tuple(tid[t] for t in row[:n])
            p = ''.join(seq)
            if p in sp:
                continue
            old = cand.get(p)
            if old is None or cnt > old[1]:
                cand[p] = (seq, cnt, n)
    if 'k5' in z.files:                              # 5–8 token 的纯空白串 n-gram
        ws_tokens = json.load(open(rule_file('ws_tokens', rule, tag), encoding='utf-8'))
        k, c = z['k5'], z['c5']
        m = c >= MIN_COUNT
        for key, cnt in zip(k[m].tolist(), c[m].tolist()):
            seq = ST.ws_key_tokens(np.uint64(key), ws_tokens)
            p = ''.join(seq)
            old = cand.get(p)
            if old is None or cnt > old[1]:
                cand[p] = (seq, cnt, len(seq))
    return cand


class Simulator:
    def __init__(self, workers, sources, attach=True, wide=False):
        self.W = workers
        self.tasks = [(s, p) for s in sources for p in C.stat_shards(s)]
        self.pieces = None                 # 子词表（None = 不做子词兜底）
        self.rule = 'r4'
        self.attach = attach               # 前导空格贴到词上（与 s03 的统计口径一致）
        self.wide = wide                   # 宽模式成词（与 s03 的统计口径一致）

    def run(self, active, known):
        t0 = time.time()
        counts = {}
        chars = Counter()
        with Pool(self.W, initializer=ST._init,
                  initargs=(list(active), True, None, self.rule, False, known, self.pieces, self.attach, self.wide)) as pool:
            for s, cnt, ch, nt in pool.imap_unordered(ST.w_units, self.tasks):
                counts.setdefault(s, Counter()).update(cnt)
                chars[s] += ch
        print('  simulate: merges %d, known %d, subwords %s  %.0fs' % (
            len(active), len(known), 'off' if self.pieces is None else len(self.pieces), time.time() - t0), flush=True)
        return dict(counts), dict(chars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--profiles', default=','.join(str(p) for p in PROFILES))
    ap.add_argument('--rule', default='r4', help='短语合法性规则（见 stats.py）：r1 保守 / r2 均衡 / r4 默认 / r3 最大')
    ap.add_argument('--suffix', default='', help='产物名后缀，如 _r2')
    ap.add_argument('--weights', default='default', help='混合权重：default / balanced / bilingual / JSON 字符串')
    ap.add_argument('--init-merges', default='', help='初始回并集合取自某个产物的 merges.json（省去前几轮迭代）')
    ap.add_argument('--no-subwords', action='store_true', help='关闭子词兜底（消融用）')
    ap.add_argument('--force-subwords', default='none', choices=['none', 'auto', 'all'],
                    help='子词表是否强制进头部：none = 和其它单元一样按节省量竞争（默认）；auto = vmax>=49152 时全部强制；all = 总是')
    ap.add_argument('--force-scripts', default='',
                    help='允许强制的子词表，逗号分隔（如 ascii,latin,cyr）；默认 ascii，权重里有其它语言时加 latin，有俄语时加 cyr')
    ap.add_argument('--no-attach-space', action='store_true', help='关闭"前导空格贴到词上"（消融用）')
    ap.add_argument('--dump-units', action='store_true', help='把每个 profile 收敛后的单元频次存成 results/units_<name>.pkl（调权重用）')
    ap.add_argument('--tag', default='', help='读写带后缀的统计文件（raw_unigram<tag>.pkl、ngrams_<rule><tag>.npz、subwords<tag>.json）')
    ap.add_argument('--wide-letters', action='store_true',
                    help='宽模式成词（多语言版；统计文件必须也是 --wide-letters 收集的）；默认强制全部子词表进头部')
    a = ap.parse_args()
    attach = not a.no_attach_space
    wide = a.wide_letters
    profiles = sorted({int(x) for x in a.profiles.split(',') if x})
    assert DEFAULT_PROFILE in profiles or len(profiles) >= 1
    order = ([DEFAULT_PROFILE] if DEFAULT_PROFILE in profiles else [profiles[0]]) + [p for p in profiles if p != (DEFAULT_PROFILE if DEFAULT_PROFILE in profiles else profiles[0])]
    sources = C.stats_sources()
    weights = (C.preset_weights(a.weights) if (a.weights == 'default' or a.weights in WEIGHT_PRESETS)
               else json.loads(a.weights))
    sim = Simulator(a.workers, sources, attach, wide)
    sim.rule = a.rule

    raw = pickle.load(open(os.path.join(C.RESULTS, 'raw_unigram%s.pkl' % a.tag), 'rb'))
    special = VB.legacy_specials()
    print('special tokens: %d  %s ... %s' % (len(special), special[:3], special[-2:]), flush=True)
    t0 = time.time()
    legacy = VB.legacy_vocab()
    print('legacy vocab: %d  (%.0fs)' % (len(legacy), time.time() - t0), flush=True)
    pieces = None
    if not a.no_subwords:
        swp = os.path.join(C.RESULTS, 'subwords%s.json' % a.tag)
        if os.path.exists(swp):
            d_ = json.load(open(swp, encoding='utf-8'))
            pieces = d_.get('tables') or {'ascii': d_['pieces']}
            print('subwords: %s from %s' % ({k: len(v) for k, v in pieces.items()}, swp), flush=True)
    sim.pieces = pieces
    # 哪些文字的子词表允许强制进头部：ASCII 总是；拉丁扩展只在权重里有其它语言语料时；西里尔只在权重里有俄语语料时；
    # 宽模式（多语言版）下全部子词表都强制（它们就是为了其它语言才学的）
    force_scripts = ([x for x in a.force_scripts.split(',') if x] if a.force_scripts else
                     (sorted(pieces) if (wide and pieces) else
                      ['ascii'] + (['latin'] if (pieces and 'latin' in pieces and weights.get('xlang', 0) > 0) else [])
                      + (['cyr'] if (pieces and 'cyr' in pieces and weights.get('ru', 0) > 0) else [])))
    cand = load_candidates(a.rule, a.tag)
    print('phrase candidates (rule=%s, count>=%d): %d' % (a.rule, MIN_COUNT, len(cand)), flush=True)
    ranked = sorted(cand.items(), key=lambda kv: (-kv[1][1] * (kv[1][2] - 1), kv[0]))
    active = sorted(kv[1][0] for kv in ranked[:K0])
    top = ranked[:30]
    print('M0: %d merges; top: %s' % (len(active), ' | '.join('%s×%d' % (p, v[1]) for p, v in top)), flush=True)
    merge_seqs = {p: v[0] for p, v in cand.items()}
    top_merges = sorted(kv[1][0] for kv in ranked[:K0])
    if a.init_merges:
        # 初始回并集合 = 上一版产物的回并集合 ∪ 按原始节省排序的前 K0 个候选。
        # 必须并入候选：像 '\n    '（5 个 token）这种新规则的短语，只有先被回并过才会在计数里出现，
        # 单用旧产物初始化会让它永远激活不了（先有鸡还是先有蛋）。
        init = json.load(open(a.init_merges, encoding='utf-8'))
        valid = set(merge_seqs.values())
        active = sorted((set(tuple(m) for m in init) & valid) | set(top_merges))
        print('init merges from %s: %d  ∪ top-%d 候选 → %d' % (a.init_merges, len(init), K0, len(active)), flush=True)
    else:
        active = sorted(top_merges)

    report = {'profiles': {}, 'n_candidates': len(cand), 'M0': len(active), 'rule': a.rule, 'suffix': a.suffix, 'tag': a.tag,
              'weights': weights, 'subwords': 0 if pieces is None else len(pieces), 'wide_letters': wide,
              'force_subwords': a.force_subwords, 'force_scripts': force_scripts, 'attach_space': attach}
    prev_active = active
    known = known_set(raw['counts'], 3, wide)        # 第 1 轮：raw token 频次 ≥ 3 的词 / 标识符
    for vmax in order:
        name = profile_name(vmax) + a.suffix
        out_dir = os.path.join(C.ARTIFACTS, name)
        active = prev_active
        seen = []
        res = None
        same = False
        rnd = 0
        for rnd in range(1, 7):
            key = list(active)
            if key in seen:                    # 振荡：接受当前状态
                print('[%s] merge 集合出现循环，接受上一轮结果' % name, flush=True)
                break
            seen.append(key)
            counts, chars = sim.run(active, known)
            known = known_set(counts, 3, wide)
            res = VB.build_vocab(counts, weights, chars, legacy, special, out_dir, vmax, merge_seqs=merge_seqs,
                                 label='%s r%d' % (name, rnd), a_step=128, subwords=pieces, force_scripts=force_scripts,
                                 force_subwords=a.force_subwords, attach_space=attach, wide_letters=wide)
            new_active = sorted(tuple(m) for m in res['merges'])
            same = new_active == active
            print('[%s] round %d: merges %d -> %d %s  (%.0fs)' % (name, rnd, len(active), len(new_active), '收敛' if same else '', time.time() - T0), flush=True)
            if same:
                break
            active = new_active
        prev_active = active
        if a.dump_units:
            pickle.dump({'counts': counts, 'chars': chars, 'merges': active, 'known': known, 'weights': weights, 'name': name,
                         'pieces': pieces, 'attach': attach, 'wide': wide, 'force_subwords': a.force_subwords, 'force_scripts': force_scripts},
                        open(os.path.join(C.RESULTS, 'units_%s.pkl' % name), 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
        m = dict(res['meta'])
        m.pop('scan_curve', None)
        m['rounds'] = rnd
        m['converged'] = same
        report['profiles'][name] = m
        json.dump(report, open(os.path.join(C.ARTIFACTS, 'build_report%s.json' % a.suffix), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('ALL DONE %.0fs' % (time.time() - T0))


if __name__ == '__main__':
    main()
