# -*- coding: utf-8 -*-
"""s00b_fetch_ru.py — 抓取俄文维基一个分片（250 MB，hf-mirror），给统计语料补一个 ru 来源。

留出集 eval_xlang 里的俄文来自本仓库 critical_tokenization 的俄文文学缓存（Tolstoy 等），与维基零重叠。
用法：  .venv\\Scripts\\python.exe scripts\\s00b_fetch_ru.py [--workers 16] [--chars 15000000]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def download(url, dst, expect_size=None, chunk=1 << 21):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + '.part'
    have = os.path.getsize(part) if os.path.exists(part) else 0
    t0 = time.time()
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (openashvoc2 research)', **({'Range': 'bytes=%d-' % have} if have else {})})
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
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--chars', type=int, default=15_000_000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ext = os.path.join(C.DATA, 'ext')
    dst = os.path.join(ext, 'ruwiki_20231101_train-00002.parquet')
    if not os.path.exists(dst):
        print('downloading ru wiki shard (250 MB) from hf-mirror ...', flush=True)
        n, dt = download('https://hf-mirror.com/datasets/wikimedia/wikipedia/resolve/main/20231101.ru/train-00002-of-00021.parquet',
                         dst, expect_size=249899379)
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
    d = os.path.join(C.DATA, 'stats', 'ru')
    os.makedirs(d, exist_ok=True)
    for old in os.listdir(d):
        os.remove(os.path.join(d, old))
    for w in range(a.workers):
        C.write_jsonl(os.path.join(d, 'sh%02d.jsonl' % w), docs[w::a.workers])
    man_p = os.path.join(C.DATA, 'manifest.json')
    man = json.load(open(man_p, encoding='utf-8'))
    man['stats']['ru'] = {'docs': len(docs), 'chars': tot, 'shards': a.workers, 'note': 'ru wiki 20231101 shard-02, first %d row groups' % rg}
    json.dump(man, open(man_p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('ru stats: %d docs, %d chars (%d row groups) -> %d shards' % (len(docs), tot, rg, a.workers))


if __name__ == '__main__':
    main()
