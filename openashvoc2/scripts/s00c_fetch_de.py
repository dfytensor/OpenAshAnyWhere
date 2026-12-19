# -*- coding: utf-8 -*-
"""s00c_fetch_de.py — 抓取德文维基一个分片（hf-mirror），给统计语料补一个 de 来源。

为什么要补：xlang 来源里的德文只有 9 万字符（crosslang 缓存德文部分本来就短），而留出集 eval_xlang 里德文占 13%，
德文的常用词进不了头部。维基与留出集（Gutenberg 德文文学）零重叠。
用法：  .venv\\Scripts\\python.exe scripts\\s00c_fetch_de.py [--workers 4] [--chars 3000000]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402


def download(url, dst, expect_size=None, chunk=1 << 21):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + '.part'
    have = os.path.getsize(part) if os.path.exists(part) else 0
    t0 = time.time()
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (openashvoc2 research)',
                                               **({'Range': 'bytes=%d-' % have} if have else {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = None
        cr = r.headers.get('Content-Range')
        if cr and '/' in cr:
            total = int(cr.split('/')[-1])
        if have and r.status != 206:
            have = 0
        done = have
        last = time.time()
        with open(part, 'ab' if have else 'wb') as f:
            while True:
                b = r.read(chunk)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if time.time() - last > 15:
                    print('    %6.1f MB  %5.2f MB/s' % (done / 2**20, done / 2**20 / (time.time() - t0)), flush=True)
                    last = time.time()
    if total is not None and done != total:
        raise IOError('size mismatch: %d != %d' % (done, total))
    if expect_size and done != expect_size:
        raise IOError('size mismatch: %d != %d' % (done, expect_size))
    os.replace(part, dst)
    return done, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--chars', type=int, default=3_000_000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ext = os.path.join(C.DATA, 'ext')
    dst = os.path.join(ext, 'dewiki_20231101_train-00019.parquet')
    if not os.path.exists(dst):
        print('downloading de wiki shard (228 MB) from hf-mirror ...', flush=True)
        n, dt = download('https://hf-mirror.com/datasets/wikimedia/wikipedia/resolve/main/20231101.de/train-00019-of-00020.parquet',
                         dst, expect_size=228498582)
        print('   done %.0fs' % dt, flush=True)
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(dst)
    docs, tot, rg = [], 0, 0
    while tot < a.chars and rg < pf.metadata.num_row_groups:
        t = pf.read_row_group(rg, columns=['title', 'text'])
        for ti, tx in zip(t.column('title').to_pylist(), t.column('text').to_pylist()):
            d = (ti + '\n' + tx)[:4000]
            if len(d) >= 200:
                docs.append(d)
                tot += len(d)
                if tot >= a.chars:
                    break
        rg += 1
    d = os.path.join(C.DATA, 'stats', 'de')
    os.makedirs(d, exist_ok=True)
    for old in os.listdir(d):
        os.remove(os.path.join(d, old))
    for w in range(a.workers):
        C.write_jsonl(os.path.join(d, 'sh%02d.jsonl' % w), docs[w::a.workers])
    man_p = os.path.join(C.DATA, 'manifest.json')
    man = json.load(open(man_p, encoding='utf-8'))
    man['stats']['de'] = {'docs': len(docs), 'chars': tot, 'shards': a.workers,
                          'note': 'de wiki 20231101 shard-19, first %d row groups（补充：xlang 里德文只有 9 万字符）' % rg}
    json.dump(man, open(man_p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('de stats: %d docs, %d chars (%d row groups) -> %d shards' % (len(docs), tot, rg, a.workers))


if __name__ == '__main__':
    main()
