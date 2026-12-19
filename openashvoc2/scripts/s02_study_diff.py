# -*- coding: utf-8 -*-
"""s02_study_diff.py — rjieba 与 Python jieba 的切分差异研究（留出集上，全部可复现）。

对每个评测集：
  · 三种切分的 token 数：jieba(HMM=True) / rjieba(hmm=True) / rjieba(hmm=False)
  · 文档级完全一致率；rjieba 多出来的 token（= 它合并出来的单元）按类别统计
  · 各切分对旧词典 vocabulary_nnn.json（452 万条）的命中率 → 说明"为什么词表要按 rjieba 重新收集"
  · 单进程切分速度
产物：results/s02_diff.json
用法：  .venv\\Scripts\\python.exe scripts\\s02_study_diff.py [--max-docs 1500]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
CONN = set('+#&._%-')


def cls(tok):
    if tok.isascii():
        return 'ascii+连接符' if any(c in CONN for c in tok) else 'ascii'
    return '非ASCII'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-docs', type=int, default=1500)
    a = ap.parse_args()
    import jieba
    import rjieba
    jieba.setLogLevel(60)
    jieba.initialize()
    rj = rjieba.Jieba()
    rj.cut('预热', True)
    legacy = set(json.load(open(C.LEGACY_VOCAB, encoding='utf-8'))['voc'])
    head20k = set(sorted(legacy, key=lambda w: w)[:0])  # 占位（旧 1 码区按 vocabulary_nnn 的前 2.09 万条近似）
    voc_list = json.load(open(C.LEGACY_VOCAB, encoding='utf-8'))['voc']
    head20k = set(voc_list[:20909])
    del voc_list

    res = {}
    for name in C.eval_sets():
        docs = C.read_docs(C.eval_path(name))[:a.max_docs]
        nchar = sum(len(d) for d in docs)
        r = {'docs': len(docs), 'chars': nchar}
        tj = tj0 = tr = tn = 0
        same_t = same_n = same_00 = 0
        over = Counter()          # rjieba(hmm=True) 相对 jieba(HMM=True) 多产出的 token
        under = Counter()         # jieba 有而 rjieba(hmm=True) 没有的
        cj, cr = Counter(), Counter()
        t0 = time.perf_counter()
        segs_j = [jieba.lcut(d, HMM=True) for d in docs]
        r['jieba_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        segs_j0 = [jieba.lcut(d, HMM=False) for d in docs]
        r['jieba_nohmm_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        segs_t = [rj.cut(d, True) for d in docs]
        r['rjieba_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        segs_n = [rj.cut(d, False) for d in docs]
        r['rjieba_nohmm_s'] = time.perf_counter() - t0
        for sj0, sj, st, sn in zip(segs_j0, segs_j, segs_t, segs_n):
            tj += len(sj)
            tj0 += len(sj0)
            tr += len(st)
            tn += len(sn)
            same_t += (sj == st)
            same_00 += (sj0 == sn)          # 公平对照：两边都关 HMM
            same_n += (sj == sn)
            cj.update(sj)
            cr.update(st)
            a1, a2 = Counter(sj), Counter(st)
            over.update({k: v for k, v in (a2 - a1).items()})
            under.update({k: v for k, v in (a1 - a2).items()})
        r.update({'tokens_jieba': tj, 'tokens_jieba_nohmm': tj0, 'tokens_rjieba': tr, 'tokens_rjieba_nohmm': tn,
                  'cpt_jieba': nchar / max(1, tj), 'cpt_jieba_nohmm': nchar / max(1, tj0),
                  'cpt_rjieba': nchar / max(1, tr), 'cpt_rjieba_nohmm': nchar / max(1, tn),
                  'doc_identical_hmm': same_t / max(1, len(docs)), 'doc_identical_nohmm_vs_hmm': same_n / max(1, len(docs)),
                  'doc_identical_nohmm_both': same_00 / max(1, len(docs)),
                  'Mchars_per_s_jieba': nchar / r['jieba_s'] / 1e6, 'Mchars_per_s_rjieba': nchar / r['rjieba_s'] / 1e6,
                  'speedup': r['jieba_s'] / r['rjieba_s'],
                  'speedup_nohmm': r['jieba_nohmm_s'] / r['rjieba_nohmm_s']})
        ov = sum(over.values())
        r['rjieba_extra_tokens'] = ov
        r['rjieba_extra_by_class'] = dict(Counter({c: sum(v for k, v in over.items() if cls(k) == c) for c in ('ascii+连接符', 'ascii', '非ASCII')}))
        r['top_extra'] = over.most_common(25)
        r['top_missing_in_jieba'] = under.most_common(15)
        r['legacy_dict_hits'] = {'jieba': sum(v for k, v in cj.items() if k in legacy) / max(1, tj),
                                 'rjieba': sum(v for k, v in cr.items() if k in legacy) / max(1, tr)}
        r['legacy_head_hits'] = {'jieba': sum(v for k, v in cj.items() if k in head20k) / max(1, tj),
                                 'rjieba': sum(v for k, v in cr.items() if k in head20k) / max(1, tr)}
        miss = Counter({k: v for k, v in cr.items() if k not in legacy})
        r['rjieba_distinct_not_in_legacy'] = len(miss)
        r['rjieba_distinct'] = len(cr)
        r['top_not_in_legacy'] = miss.most_common(25)
        r['not_in_legacy_by_class'] = dict(Counter({c: sum(v for k, v in miss.items() if cls(k) == c) for c in ('ascii+连接符', 'ascii', '非ASCII')}))
        res[name] = r
        print('%-10s chars %9d | 字/token jieba %.3f  rjieba %.3f | 文档一致(HMM) %.1f%% | 两边关HMM 一致 %.1f%% | 旧词典命中 %.2f%% → %.2f%% | 速度 %.2f → %.2f M字/s (x%.1f)' % (
            name, nchar, r['cpt_jieba'], r['cpt_rjieba'], 100 * r['doc_identical_hmm'], 100 * r['doc_identical_nohmm_both'],
            100 * r['legacy_dict_hits']['jieba'], 100 * r['legacy_dict_hits']['rjieba'], r['Mchars_per_s_jieba'], r['Mchars_per_s_rjieba'], r['speedup']), flush=True)
        print('           rjieba 多产出 token %d: %s' % (r['rjieba_extra_tokens'], r['rjieba_extra_by_class']), flush=True)
        print('           多产出 TOP: %s' % ' | '.join('%s×%d' % kv for kv in r['top_extra'][:14]), flush=True)
        print('           不在旧词典: %d/%d 种, 按类 %s; TOP: %s' % (r['rjieba_distinct_not_in_legacy'], r['rjieba_distinct'], r['not_in_legacy_by_class'],
                                                             ' | '.join('%s×%d' % kv for kv in r['top_not_in_legacy'][:14])), flush=True)
    json.dump(res, open(os.path.join(C.RESULTS, 's02_diff.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved results/s02_diff.json')


if __name__ == '__main__':
    main()
