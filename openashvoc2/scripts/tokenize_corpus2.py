# -*- coding: utf-8 -*-
"""tokenize_corpus2.py — 用 OpenASHVoc2 把 parquet 语料编码成 token 流（仓库 tokenize_corpus.py 的升级版）。

产物格式与 tokenize_corpus.py 完全一致（训练侧不用改）：
    part-XXX.u16.npy（或 .u32.npy，词表 > 65536 时）   该分片全部文档的 token，连续存放
    part-XXX.off.npy                                   文档偏移（uint64，长度 = 文档数 + 1）
    manifest.json                                      每分片文档数 / token 数 / 字符数 / 词表 meta.json 的 SHA-256
        <分片>.parquet
读取列：content（与 tokenize_corpus.py 相同）。row group 并行：每个 worker 独立读一个 row group 并编码，文本不经过父进程
（row group 数 < 2 或 workers=1 时退回"父进程按批分发"模式）。
运行环境：Windows 侧 openashvoc2\\.venv（rjieba / numpy / pyarrow）；不碰 WSL 训练环境。

用法：
  .venv\\Scripts\\python.exe scripts\\tokenize_corpus2.py --artifact artifacts\\u16 ^
      --src F:\\OpenASH_data\\ultrafineweb_zh --prefix ultrafineweb-zh- --first 1 --last 12 ^
      --out F:\\OpenASH_data\\ufw_zh_tokens_v2 --workers 16
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402

VOC = None
MAX_DOC = 8192
DTYPE = np.uint16


def _init(artifact, max_doc):
    global VOC, MAX_DOC, DTYPE
    VOC = OpenASHVoc2(artifact)
    MAX_DOC = max_doc
    DTYPE = np.uint16 if VOC.vocab_size <= 65536 else np.uint32


def _encode(texts):
    ids_all, lens, nchars = [], [], 0
    for t in texts:
        if not t:
            continue
        ids = np.frombuffer(VOC.encode_u32(t), dtype=np.uint32)     # 不经过 Python list（Rust 单趟编码器直接出 uint32）
        nchars += len(t)
        if not ids.size:
            continue
        if ids.size > MAX_DOC:
            ids = ids[:MAX_DOC]
        ids_all.append(ids.astype(DTYPE))
        lens.append(ids.size)
    if not ids_all:
        return np.zeros(0, DTYPE), np.zeros(0, np.uint64), 0
    return np.concatenate(ids_all), np.asarray(lens, dtype=np.uint64), nchars


def file_sha256(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _encode_rg(args):
    """一个 worker 负责一个 row group：自己读 parquet、自己编码，文本不经过父进程。args=(src, rg)"""
    src, rg = args
    pf = pq.ParquetFile(src)
    texts = pf.read_row_group(rg, columns=['content']).column('content').to_pylist()
    return _encode(texts)


def process_part(args):
    src, out_dir, idx, workers, batch, max_rgs, artifact, threads = args
    t0 = time.time()
    pf = pq.ParquetFile(src)
    n_rgs = pf.num_row_groups if max_rgs <= 0 else min(max_rgs, pf.num_row_groups)
    results = []
    if threads > 0:
        # 线程模式（需要 Rust 单趟编码器）：一个进程、一份词表，编码热循环不持有 GIL，所以线程可以并行；
        # N 个线程只占一份词表的内存（多进程模式每个 worker 各加载一份）。文档顺序与 parquet 相同。
        from concurrent.futures import ThreadPoolExecutor
        assert getattr(VOC, '_rs', None) is not None, '线程模式需要 Rust 单趟编码器（scripts/build_rs.py）；否则请用 --threads 0'
        with ThreadPoolExecutor(threads) as ex:
            for rg in range(n_rgs):
                texts = pf.read_row_group(rg, columns=['content']).column('content').to_pylist()
                size = max(1, (len(texts) + threads - 1) // threads)
                results.extend(ex.map(_encode, [texts[i:i + size] for i in range(0, len(texts), size)]))
                print('  part %03d row group %d/%d: %d rows read | %.2fB tokens | %.0f s' % (
                    idx, rg + 1, n_rgs, len(texts), sum(r[0].size for r in results) / 1e9, time.time() - t0), flush=True)
    else:
        with Pool(workers, initializer=_init, initargs=(artifact, MAX_DOC)) as pool:
            if n_rgs >= 2 and workers > 1:
                # row-group 并行：每个 worker 独立读一个 row group（UFW 每片 10 个 row group，各约 7,500 万字符）
                for i, (u, lens, nc) in enumerate(pool.imap(_encode_rg, [(src, rg) for rg in range(n_rgs)]), 1):
                    results.append((u, lens, nc))
                    print('  part %03d row group %d/%d done | %d docs | %.2fB tokens | %.0f s' % (
                        idx, i, n_rgs, len(lens), sum(r[0].size for r in results) / 1e9, time.time() - t0), flush=True)
            else:
                for rg in range(n_rgs):
                    texts = pf.read_row_group(rg, columns=['content']).column('content').to_pylist()
                    batches = [texts[i:i + batch] for i in range(0, len(texts), batch)]
                    for u, lens, nc in pool.imap(_encode, batches, chunksize=1):
                        results.append((u, lens, nc))
                    print('  part %03d row group %d/%d: %d rows read | %.2fB tokens | %.0f s' % (
                        idx, rg + 1, n_rgs, len(texts), sum(r[0].size for r in results) / 1e9, time.time() - t0), flush=True)
    chunks = [r[0] for r in results if r[0].size]
    off_chunks = [r[1] for r in results if r[0].size]
    nchars = sum(r[2] for r in results)
    ndocs = sum(len(r[1]) for r in results)
    u = np.concatenate(chunks) if chunks else np.zeros(0, DTYPE)
    off = np.concatenate(off_chunks) if off_chunks else np.zeros(0, np.uint64)
    off = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(off)])
    assert int(off[-1]) == u.size
    ext = 'u16' if u.dtype == np.uint16 else 'u32'
    stem = os.path.join(out_dir, 'part-%03d' % idx)
    tag = '' if n_rgs == pf.metadata.num_row_groups else '-pilot%drg' % n_rgs
    np.save(stem + tag + '.%s.npy' % ext, u)
    np.save(stem + tag + '.off.npy', off)
    meta = {'part': idx, 'row_groups': n_rgs, 'source': os.path.basename(src),
            'source_sha256': file_sha256(src) if n_rgs == pf.metadata.num_row_groups else None,
            'docs': int(ndocs), 'tokens': int(u.size), 'chars': int(nchars),
            'tokens_per_char': round(float(u.size / max(1, nchars)), 4), 'dtype': ext,
            'max_token_id': int(u.max()), 'seconds': round(time.time() - t0, 1)}
    print('part %03d DONE: %d docs | %d tokens | %d chars | %.3f tokens/char | %.0f s' % (
        idx, ndocs, u.size, nchars, meta['tokens_per_char'], meta['seconds']), flush=True)
    return meta


def main():
    global MAX_DOC
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifacts', 'u16'))
    ap.add_argument('--src', default=r'F:\OpenASH_data\ultrafineweb_zh')
    ap.add_argument('--prefix', default='ultrafineweb-zh-part-')
    ap.add_argument('--suffix', default='-of-256.parquet')
    ap.add_argument('--first', type=int, required=True)
    ap.add_argument('--last', type=int, required=True)
    ap.add_argument('--out', default=r'F:\OpenASH_data\ufw_zh_tokens_v2')
    ap.add_argument('--workers', type=int, default=16, help='row-group 并行时有效并行度 = min(workers, row group 数)')
    ap.add_argument('--threads', type=int, default=0,
                    help='>0 时改用线程模式：单进程、一份词表、N 个线程并行编码（需要 Rust 单趟编码器；内存只有多进程模式的 1/N）')
    ap.add_argument('--batch', type=int, default=2000)
    ap.add_argument('--max_doc_tokens', type=int, default=8192)
    ap.add_argument('--max_row_groups', type=int, default=0, help='pilot: 只读每个分片的前 N 个 row group（0 = 全部）')
    ap.add_argument('--log', default='', help='同时把控制台输出追加到这个 UTF-8 文件')
    a = ap.parse_args()
    MAX_DOC = a.max_doc_tokens
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if a.log:
        class _Tee:
            def __init__(self, a_, b_):
                self.a_, self.b_ = a_, b_

            def write(self, s):
                self.a_.write(s)
                self.b_.write(s)

            def flush(self):
                self.a_.flush()
                self.b_.flush()
        sys.stdout = _Tee(sys.stdout, open(a.log, 'a', encoding='utf-8'))
    voc = OpenASHVoc2(a.artifact)
    meta_sha = file_sha256(os.path.join(a.artifact, 'meta.json'))
    print('OpenASHVoc2 %s: V=%d (S=%d H=%d a=%d b=%d) merges=%d' % (
        a.artifact, voc.vocab_size, voc.S, voc.H, voc.a, voc.b, voc.n_merges), flush=True)
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, 'manifest.json')
    manifest = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {}
    if manifest.get('tokenizer') and manifest['tokenizer'].get('meta_sha256') != meta_sha:
        raise SystemExit('输出目录的 manifest 属于另一个词表（meta.json SHA 不同），请换 --out')
    manifest['tokenizer'] = {'name': 'OpenASHVoc2', 'artifact': os.path.basename(os.path.normpath(a.artifact)),
                             'vocab_size': voc.vocab_size, 'meta_sha256': meta_sha}
    if a.threads > 0:
        _init(a.artifact, MAX_DOC)                      # 线程模式：主进程里的这份词表被所有线程共用
    for idx in range(a.first, a.last + 1):
        src = os.path.join(a.src, '%s%03d%s' % (a.prefix, idx, a.suffix))
        if not os.path.exists(src):
            print('missing %s - skipped' % src, flush=True)
            continue
        meta = process_part((src, a.out, idx, a.workers, a.batch, a.max_row_groups, a.artifact, a.threads))
        if a.max_row_groups <= 0:
            manifest['part-%03d' % idx] = meta
            json.dump(manifest, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('TOKENIZE DONE | %d parts | %d tokens total' % (
        len([k for k in manifest if k.startswith('part-')]), sum(m['tokens'] for k, m in manifest.items() if k.startswith('part-'))), flush=True)


if __name__ == '__main__':
    main()
