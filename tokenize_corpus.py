# -*- coding: utf-8 -*-
"""tokenize_corpus.py — 把 parquet 语料（每行一篇文档，列 text）用本项目现有的分词器 OpenASHVoc（jieba + 23,004 词表）
编码成 token 流并落盘。与 MiniMind 缓存同一套分词（逐文档 voc.encode），因此与此前全部模型的词表完全一致。

运行环境：Windows 侧 F:\\OpenASH2605\\.venv（jieba / pyarrow / numpy）；不碰 WSL 的训练环境。
用法：
  .venv\\Scripts\\python.exe tokenize_corpus.py --parts F:\\OpenASH_data\\ultrafineweb_zh --first 1 --last 1
      --out F:\\OpenASH_data\\ufw_zh_tokens --workers 12
每个分片输出两个文件（都在 --out 下）：
  part-XXX.u16        该分片全部文档的 token，uint16 连续存放（词表 23,004 < 65,536），文档首尾相接、不加分隔符
  part-XXX.off.npy    文档偏移（uint64，长度 = 文档数 + 1），文档 i 的 token 是 u16[off[i]:off[i+1]]
另写 manifest.json（每个分片的文档数、token 数、字符数、来源文件的 SHA-256）。
过滤：只丢空文档（0 个 token）与超过 --max_doc_tokens 的文档（截断，默认 8192，与训练窗长 384 相比已很长）。
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

REPO = r'F:\OpenASH2605'
VOC = None
MAX_DOC = 8192


def _init(max_doc):
    global VOC, MAX_DOC
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    from open_ash_voc import OpenASHVoc
    VOC = OpenASHVoc(agent_voc_path=os.path.join(REPO, 'open_ash_voc_agent.json'))
    # 词表文件里有两条格式不合规的代理词条目（2026-12-19 在第 013 片上首次碰到，编码器会直接崩溃）：
    #   '99705' -> '90d124r1122'（分隔符应为 t）与 '_corrupted_' -> '_fix_'。它们此前从未在任何语料里出现过，
    #   所以剔除它们不改变任何已生成数据的编码；这两个词改为走下面的逐字符编码分支。
    _bad = [t for t, i in VOC.agent_token_to_id.items() if not re.fullmatch(r'\d+t\d+(r\d+)?', str(i))]
    for t in _bad:
        del VOC.agent_token_to_id[t]
    if _bad:
        print('  [vocab] dropped %d malformed agent-vocab entries: %r' % (len(_bad), _bad[:8]), flush=True)
    MAX_DOC = max_doc


def _encode(texts):
    ids_all, lens, nchars = [], [], 0
    for t in texts:
        if not t:
            continue
        ids = VOC.encode(t)
        nchars += len(t)
        if not ids:
            continue
        if len(ids) > MAX_DOC:
            ids = ids[:MAX_DOC]
        ids_all.append(np.asarray(ids, dtype=np.uint16))
        lens.append(len(ids))
    if not ids_all:
        return np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint64), 0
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


def process_part(args):
    src, out_dir, idx, workers, batch, max_rgs = args
    t0 = time.time()
    pf = pq.ParquetFile(src)
    chunks, off_chunks, nchars = [], [], 0
    ndocs = 0
    n_rgs = pf.num_row_groups if max_rgs <= 0 else min(max_rgs, pf.num_row_groups)
    with Pool(workers, initializer=_init, initargs=(MAX_DOC,)) as pool:
        done_rows = 0
        for rg in range(n_rgs):
            texts = pf.read_row_group(rg, columns=['content']).column('content').to_pylist()
            batches = [texts[i:i + batch] for i in range(0, len(texts), batch)]
            for u16, lens, nc in pool.imap(_encode, batches, chunksize=1):
                if u16.size:
                    chunks.append(u16)
                    off_chunks.append(lens)
                    nchars += nc
                    ndocs += len(lens)
            done_rows += len(texts)
            print('  part %03d row group %d/%d: %d rows read | %d docs kept | %.2fB tokens | %.0f s' % (
                idx, rg + 1, n_rgs, done_rows, ndocs, sum(c.size for c in chunks) / 1e9, time.time() - t0), flush=True)
    u16 = np.concatenate(chunks)
    off = np.concatenate(off_chunks)
    off = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(off)])
    assert int(off[-1]) == u16.size
    stem = os.path.join(out_dir, 'part-%03d' % idx)
    tag = '' if n_rgs == pf.metadata.num_row_groups else '-pilot%drg' % n_rgs
    np.save(stem + tag + '.u16.npy', u16)             # 单个 uint16 数组；训练时 np.load(mmap_mode='r')
    np.save(stem + tag + '.off.npy', off)
    meta = {'part': idx, 'row_groups': n_rgs, 'source': os.path.basename(src), 'source_sha256': file_sha256(src) if n_rgs == pf.metadata.num_row_groups else None,
            'docs': int(ndocs), 'tokens': int(u16.size), 'chars': int(nchars),
            'tokens_per_char': round(float(u16.size / max(1, nchars)), 4),
            'max_token_id': int(u16.max()), 'seconds': round(time.time() - t0, 1)}
    print('part %03d DONE: %d docs | %d tokens | %d chars | %.3f tokens/char | %.0f s' % (
        idx, ndocs, u16.size, nchars, meta['tokens_per_char'], meta['seconds']), flush=True)
    return meta


def main():
    global MAX_DOC
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=r'F:\OpenASH_data\ultrafineweb_zh')
    ap.add_argument('--prefix', default='ultrafineweb-zh-part-')
    ap.add_argument('--first', type=int, required=True)
    ap.add_argument('--last', type=int, required=True)
    ap.add_argument('--out', default=r'F:\OpenASH_data\ufw_zh_tokens')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 8) - 4))
    ap.add_argument('--batch', type=int, default=2000)
    ap.add_argument('--max_doc_tokens', type=int, default=8192)
    ap.add_argument('--max_row_groups', type=int, default=0, help='pilot: only the first N row groups of each part (0 = all)')
    ap.add_argument('--log', default='', help='also append the console lines to this UTF-8 file (PowerShell mangles Chinese)')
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
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, 'manifest.json')
    manifest = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {}
    for idx in range(a.first, a.last + 1):
        src = os.path.join(a.src, '%s%03d-of-256.parquet' % (a.prefix, idx))
        if not os.path.exists(src):
            print('missing %s - skipped' % src, flush=True)
            continue
        meta = process_part((src, a.out, idx, a.workers, a.batch, a.max_row_groups))
        if a.max_row_groups <= 0:
            manifest['part-%03d' % idx] = meta
            json.dump(manifest, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('TOKENIZE DONE | %d parts | %d tokens total' % (
        len(manifest), sum(m['tokens'] for m in manifest.values())), flush=True)


if __name__ == '__main__':
    main()
