# -*- coding: utf-8 -*-
"""s04b_variants.py — 消融：在 u16 预算（65,536）下量化每一项策略的贡献。

变体（都写入 artifacts/，用 s05 在同一批留出集上评测；除注明外都与对照产物 u16 相同）
  u16_nomerge   不做短语回并（只靠 rjieba 词 + 前导空格贴词 + 头部/数位分配）
  u16_nosub     关闭子词兜底层
  u16_unforced  子词表不强制进头部（按节省量自由竞争）
  u16_zhonly    混合权重只算中文来源（看英文/代码会被牺牲到什么程度）
  u16_freqhead  头部按词频选（初代做法）——与按节省量选逐字节相同，已不作为消融项
用法：  .venv\\Scripts\\python.exe scripts\\s04b_variants.py --workers 16 [--rule r4] [--weights default]
"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2 import vocab_build as VB  # noqa: E402
import s04_build_vocab as S4  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
VMAX = 65536


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--variants', default='u16_nomerge,u16_nosub,u16_unforced,u16_zhonly')
    ap.add_argument('--rule', default='r4')
    ap.add_argument('--suffix', default='')
    ap.add_argument('--weights', default='default', help='与对照产物相同的权重（default / multilingual / JSON）')
    ap.add_argument('--base', default='u16', help='对照产物名（变体从它的回并集合出发迭代）')
    a = ap.parse_args()
    sfx = a.suffix
    sources = C.stats_sources()
    sim = S4.Simulator(a.workers, sources, attach=True)
    sim.rule = a.rule
    special = VB.legacy_specials()
    legacy = VB.legacy_vocab()
    cand = S4.load_candidates(a.rule)
    merge_seqs = {p: v[0] for p, v in cand.items()}
    weights = (C.preset_weights(a.weights) if (a.weights == 'default' or a.weights in C.WEIGHT_PRESETS)
               else json.loads(a.weights))
    pieces = None
    swp = os.path.join(C.RESULTS, 'subwords.json')
    if os.path.exists(swp):
        d_ = json.load(open(swp, encoding='utf-8'))
        pieces = d_.get('tables') or {'ascii': d_['pieces']}
    force_scripts = (['ascii'] + (['latin'] if (pieces and 'latin' in pieces and weights.get('xlang', 0) > 0) else [])
                     + (['cyr'] if (pieces and 'cyr' in pieces and weights.get('ru', 0) > 0) else []))
    raw = pickle.load(open(os.path.join(C.RESULTS, 'raw_unigram.pkl'), 'rb'))
    known0 = S4.known_set(raw['counts'])
    report = {}
    rp = os.path.join(C.ARTIFACTS, 'variants_report%s.json' % sfx)
    zh_w = {k: v for k, v in C.DEFAULT_WEIGHTS.items() if k.startswith('zh') or k == 'mm_tail'}

    def iterate(name, active, weights, head_rule, seqs, max_rounds=5, pieces=None, force_subwords='auto'):
        sim.pieces = pieces
        seen = []
        same = False
        res = None
        rnd = 0
        known = known0
        for rnd in range(1, max_rounds + 1):
            key = list(active)
            if key in seen:
                break
            seen.append(key)
            counts, chars = sim.run(active, known)
            known = S4.known_set(counts)
            res = VB.build_vocab(counts, weights, chars, legacy, special, os.path.join(C.ARTIFACTS, name), VMAX,
                                 merge_seqs=seqs, label='%s r%d' % (name, rnd), head_rule=head_rule, subwords=pieces,
                                 force_scripts=force_scripts, force_subwords=force_subwords, attach_space=True)
            new_active = sorted(tuple(m) for m in res['merges'])
            same = new_active == active
            print('[%s] round %d: merges %d -> %d %s' % (name, rnd, len(active), len(new_active), '收敛' if same else ''), flush=True)
            if same:
                break
            active = new_active
        m = dict(res['meta'])
        m.pop('scan_curve', None)
        m['rounds'] = rnd
        m['converged'] = same
        report[name] = m
        json.dump(report, open(rp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    base_merges = json.load(open(os.path.join(C.ARTIFACTS, a.base + sfx, 'merges.json'), encoding='utf-8'))
    base_merges = sorted(tuple(m) for m in base_merges)
    for v in a.variants.split(','):
        if not v:
            continue
        t0 = time.time()
        name = v + sfx
        if v in ('u16_nomerge', 'u16ml_nomerge'):
            iterate(name, [], C.DEFAULT_WEIGHTS if v == 'u16_nomerge' else weights, 'savings', {})
        elif v in ('u16_nosub', 'u16ml_nosub'):
            iterate(name, base_merges, weights, 'savings', merge_seqs, pieces=None)
        elif v in ('u16_unforced', 'u16ml_unforced'):
            iterate(name, base_merges, weights, 'savings', merge_seqs, pieces=pieces, force_subwords='none')
        elif v == 'u16_zhonly':
            iterate(name, base_merges, zh_w, 'savings', merge_seqs, pieces=pieces)
        elif v == 'u16_freqhead':
            iterate(name, base_merges, C.DEFAULT_WEIGHTS, 'freq', merge_seqs, pieces=pieces)
        else:
            raise SystemExit('unknown variant ' + v)
        print('== %s done in %.0fs' % (name, time.time() - t0), flush=True)
    print('ALL DONE')


if __name__ == '__main__':
    main()
