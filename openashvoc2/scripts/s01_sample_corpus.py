# -*- coding: utf-8 -*-
"""s01_sample_corpus.py — 构建统计语料（stats）与留出评测集（eval）。

原则
  * stats 与 eval 零重叠（不同文件 / 不同行区间 / 不同分片）。
  * stats 按 worker 数切成 shard（轮转分配），后续多进程统计时每个 worker 只读自己的 shard。
  * 全部落成 JSONL（{"text": ...}），后续阶段不再依赖 pyarrow / 外部数据集。

来源
  zh_ufw     Ultra-FineWeb zh part-001 row group 0-2            eval: part-002 row group 0（每 20 篇取 1）
  en_ufw     Ultra-FineWeb en part-0001 row group 0（补充）      eval: 同文件 row group 1（每 40 篇取 1）
  zh_wiki    中文维基 20231101 train-00002 的前 150 个 row group  eval: 第 200-230 个 row group（每 10 篇取 1）
  code_stack the-stack-smol-xs 87 种语言（补充）                  eval: 全局序号 %5==0 的文件
  code_repo  本仓库根目录代码/文档 + Python 标准库源码            eval: 序号 %5==0 的文件
  zh_mm      minimind pretrain 第 0-200,000 行 + 「作文区」偶数行   eval: 第 200,000-700,000 行每 250 取 1 + 作文区奇数行每 20 取 1
  mm_tail    minimind pretrain 第 1,105,107-1,181,321 行（数学/代码/多语）偶数行   eval: 奇数行每 20 取 1
  en_mm      minimind pretrain 第 1,219,428-1,270,238 行（英文问答区）偶数行        eval: 奇数行每 25 取 1
  zh_sft     minimind sft 第 0-50,000 行                          eval: 第 100,000-140,000 行每 40 取 1
  en_gut     Gutenberg 英文（本仓库 critical_tokenization 缓存）+ wikitext-2 train   eval: en_1100000 + wikitext-2 test
  xlang      （仅评测）de/es/fr/it/pt/ru 各取前 30 万字符

用法：  .venv\\Scripts\\python.exe scripts\\s01_sample_corpus.py [--workers 16]
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
EXT = os.path.join(C.DATA, 'ext')
MM_N = 1270238
MM_ZUOWEN = (1181321, 1219428)        # 93%-96%：纯中文作文区
MM_MIXED = (1105107, 1181321)         # 87%-93%：数学/代码/多语混合区
MM_ENGLISH = (1219428, MM_N)          # 96%-100%：英文问答区
MAX_DOC = 100_000


def take(lines_iter, lo, hi, step=1, offset=0):
    """取全局行号 [lo, hi) 中满足 (i-lo-offset) % step == 0 的行文本。"""
    out = []
    for i, line in enumerate(itertools.islice(lines_iter, lo, hi), lo):
        if (i - lo - offset) % step:
            continue
        try:
            out.append(json.loads(line)['text'])
        except Exception:
            continue
    return out


def mm_lines(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            yield line


def sft_texts(path, lo, hi, step=1):
    out = []
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < lo:
                continue
            if i >= hi:
                break
            if (i - lo) % step:
                continue
            try:
                convs = json.loads(line)['conversations']
            except Exception:
                continue
            parts = []
            for m in convs:
                for k in ('content', 'reasoning_content'):
                    if m.get(k):
                        parts.append(m[k])
            if parts:
                out.append('\n'.join(parts))
    return out


def norm(texts):
    out, n = [], 0
    for t in texts:
        if not t:
            continue
        if len(t) > MAX_DOC:
            t = t[:MAX_DOC]
        out.append(t)
        n += len(t)
    return out, n


def write_shards(name, docs, workers):
    """轮转切成 workers 个 shard：data/stats/<name>/shXX.jsonl。"""
    d = os.path.join(C.DATA, 'stats', name)
    os.makedirs(d, exist_ok=True)
    for old in glob.glob(os.path.join(d, 'sh*.jsonl')):
        os.remove(old)
    paths = []
    for w in range(workers):
        p = os.path.join(d, 'sh%02d.jsonl' % w)
        C.write_jsonl(p, docs[w::workers])
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    W = a.workers
    C.ensure_dirs()
    man = {'workers': W, 'max_doc': MAX_DOC, 'stats': {}, 'eval': {}}

    def stats(name, docs, note):
        docs, n = norm(docs)
        paths = write_shards(name, docs, W)
        man['stats'][name] = {'docs': len(docs), 'chars': n, 'shards': len(paths), 'note': note}
        print('stats %-10s docs %8d  chars %12d  %s' % (name, len(docs), n, note), flush=True)

    def ev(name, docs, note=''):
        docs, n = norm(docs)
        p = C.eval_path(name)
        C.write_jsonl(p, docs)
        man['eval'][name] = {'docs': len(docs), 'chars': n, 'path': p, 'note': note}
        print('eval  %-10s docs %8d  chars %12d  %s' % (name, len(docs), n, note), flush=True)

    import pyarrow.parquet as pq
    t0 = time.time()

    # ---- zh_ufw ----
    pf = pq.ParquetFile(os.path.join(C.UFW_DIR, 'ultrafineweb-zh-part-001-of-256.parquet'))
    docs = []
    for rg in range(3):
        docs += pf.read_row_group(rg, columns=['content']).column('content').to_pylist()
    stats('zh_ufw', docs, 'UFW-zh part-001 RG0-2')
    del docs
    pf = pq.ParquetFile(os.path.join(C.UFW_DIR, 'ultrafineweb-zh-part-002-of-256.parquet'))
    ev('zh_ufw', pf.read_row_group(0, columns=['content']).column('content').to_pylist()[::20], 'UFW-zh part-002 RG0 stride 20')
    print('  %.0fs' % (time.time() - t0), flush=True)

    # ---- en_ufw ----
    pf = pq.ParquetFile(os.path.join(EXT, 'ufw_en_part0001.parquet'))
    stats('en_ufw', pf.read_row_group(0, columns=['content']).column('content').to_pylist(), 'UFW-en part-0001 RG0')
    ev('en_ufw', pf.read_row_group(1, columns=['content']).column('content').to_pylist()[::40], 'UFW-en part-0001 RG1 stride 40')
    print('  %.0fs' % (time.time() - t0), flush=True)

    # ---- zh_wiki ----
    pf = pq.ParquetFile(os.path.join(EXT, 'zhwiki_20231101_train-00002.parquet'))
    docs = []
    for rg in range(150):
        t = pf.read_row_group(rg, columns=['title', 'text'])
        titles, texts = t.column('title').to_pylist(), t.column('text').to_pylist()
        docs += [a + '\n' + b for a, b in zip(titles, texts)]
    stats('zh_wiki', docs, 'zh-wiki 20231101 file-02 RG0-149')
    del docs
    docs = []
    for rg in range(200, pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=['title', 'text'])
        titles, texts = t.column('title').to_pylist(), t.column('text').to_pylist()
        docs += [(a + '\n' + b) for a, b in zip(titles, texts)][::10]
    ev('zh_wiki', docs, 'zh-wiki file-02 RG200-end stride 10')
    print('  %.0fs' % (time.time() - t0), flush=True)

    # ---- code_stack ----
    files = sorted(glob.glob(os.path.join(EXT, 'stack_xs', '*.json')))
    st, evd = [], []
    k = 0
    for f in files:
        with open(f, encoding='utf-8') as fh:
            for line in fh:
                try:
                    c = json.loads(line).get('content')
                except Exception:
                    continue
                if not c:
                    continue
                (evd if k % 5 == 0 else st).append(c)
                k += 1
    stats('code_stack', st, 'the-stack-smol-xs 87 langs, files idx mod 5 != 0')
    ev('code_stack', evd, 'the-stack-smol-xs files idx mod 5 == 0')
    print('  %.0fs' % (time.time() - t0), flush=True)

    # ---- code_repo ----
    pylib = os.path.join(os.path.dirname(sys.base_prefix and __import__('sys').base_prefix), '..', 'Lib')
    base = __import__('sys').base_prefix
    pylib = os.path.join(base, 'Lib')
    files = C.repo_code_files() + sorted(glob.glob(os.path.join(pylib, '*.py')))
    docs = []
    for f in files:
        try:
            if os.path.getsize(f) > 3_000_000:
                continue
            docs.append(open(f, encoding='utf-8', errors='replace').read())
        except Exception:
            continue
    stats('code_repo', [d for i, d in enumerate(docs) if i % 5],
          'repo root + python-stdlib Lib, files idx mod 5 != 0 ({} of {} files)'.format(len(docs) - len(docs[::5]), len(docs)))
    ev('code_repo', docs[::5], 'repo root + python-stdlib Lib, files idx mod 5 == 0')

    # ---- minimind pretrain ----
    pre = os.path.join(C.MINIMIND, 'pretrain_t2t_mini.jsonl')
    docs = take(mm_lines(pre), 0, 200000) + take(mm_lines(pre), MM_ZUOWEN[0], MM_ZUOWEN[1], 2, 0)
    stats('zh_mm', docs, 'pretrain lines 0-200k + zuowen even lines')
    ev('zh_mm', take(mm_lines(pre), 200000, 700000, 250) + take(mm_lines(pre), MM_ZUOWEN[0], MM_ZUOWEN[1], 20, 1), 'pretrain 200k-700k stride 250 + zuowen stride 20 offset 1')
    stats('mm_tail', take(mm_lines(pre), MM_MIXED[0], MM_MIXED[1], 2, 0), 'pretrain mixed math/code/multilingual even lines')
    ev('mm_tail', take(mm_lines(pre), MM_MIXED[0], MM_MIXED[1], 20, 1), 'pretrain mixed odd lines stride 20')
    stats('en_mm', take(mm_lines(pre), MM_ENGLISH[0], MM_ENGLISH[1], 2, 0), 'pretrain english QA even lines')
    ev('en_mm', take(mm_lines(pre), MM_ENGLISH[0], MM_ENGLISH[1], 25, 1), 'pretrain english QA odd lines stride 25')
    print('  %.0fs' % (time.time() - t0), flush=True)

    # ---- sft ----
    sft = os.path.join(C.MINIMIND, 'sft_t2t_mini.jsonl')
    stats('zh_sft', sft_texts(sft, 0, 50000), 'sft lines 0-50k')
    ev('zh_sft', sft_texts(sft, 100000, 140000, 40), 'sft lines 100k-140k stride 40')
    print('  %.0fs' % (time.time() - t0), flush=True)

    # ---- english gutenberg + wikitext-2 ----
    cache = os.path.join(C.REPO, 'critical_tokenization', 'corpus_cache')
    st = ''.join(C.read_text_any(os.path.join(cache, f)) for f in ('en_200000.txt', 'en_250000.txt', 'en_400000.txt', 'en_600000.txt', 'en_700000.txt', 'en_800000.txt'))
    wt = glob.glob(os.path.join(r'F:\hf_cache\datasets\wikitext', '**', '*train*.parquet'), recursive=True)
    wte = glob.glob(os.path.join(r'F:\hf_cache\datasets\wikitext', '**', '*test*.parquet'), recursive=True)

    def wt_text(paths):
        out = []
        for p in paths:
            t = pq.read_table(p)
            col = 'text' if 'text' in t.schema.names else t.schema.names[0]
            out.append(''.join(t.column(col).to_pylist()))
        return ''.join(out)
    st += wt_text(wt)
    stats('en_gut', [st[i:i + 4000] for i in range(0, len(st), 4000)], 'Gutenberg en_* + wikitext-2 train, 4000-char chunks')
    et = C.read_text_any(os.path.join(cache, 'en_1100000.txt')) + wt_text(wte)
    ev('en_gut', [et[i:i + 4000] for i in range(0, len(et), 4000)], 'Gutenberg en_1100000 + wikitext-2 test')
    print('  %.0fs' % (time.time() - t0), flush=True)

    # ---- crosslingual eval ----
    xl = []
    for lang in ('de', 'es', 'fr', 'it', 'pt', 'ru'):
        t = C.read_text_any(os.path.join(cache, 'crosslang', lang + '.txt'))[:300000]
        xl += [t[i:i + 2000] for i in range(0, len(t), 2000)]
    ev('xlang', xl, 'de/es/fr/it/pt/ru first 300k chars each')

    json.dump(man, open(os.path.join(C.DATA, 'manifest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    tc = sum(v['chars'] for v in man['stats'].values())
    print('\nDONE stats sources %d, total chars %d (%.0f M), eval sets %d, %.0fs' % (
        len(man['stats']), tc, tc / 1e6, len(man['eval']), time.time() - t0))


if __name__ == '__main__':
    main()
