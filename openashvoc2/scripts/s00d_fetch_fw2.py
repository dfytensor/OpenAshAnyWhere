# -*- coding: utf-8 -*-
"""s00d_fetch_fw2.py — 多语言版（_xl）的统计语料：从 FineWeb-2 取 Tokka-Bench 那 99 种自然语言里除中文、英文以外的每种语言，
各取约 --mb MB 的网页文本（跳过每种语言第一个 parquet 里公开基准样本用过的开头部分，与基准样本零重叠）。

和 s09 一样用 HTTP Range 请求远程读 parquet（经 hf-mirror），不下载整片。
产物：data/stats_ml/<语言键>.jsonl（{"text": ...}）+ data/stats_ml/manifest.json。
用法：  .venv\\Scripts\\python.exe scripts\\s00d_fetch_fw2.py [--mb 10] [--workers 4]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openashvoc2 import corpus as C  # noqa: E402
from s09_public_bench import first_parquet_url, languages  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
OUT = os.path.join(C.DATA, 'stats_ml')
MB = 1024 * 1024
SKIP = {'cmn-Hani', 'eng-Latn'}                 # 中文、英文已由现有来源覆盖


def fetch(info, mb):
    """取一种语言；被限流（HTTP 429）时等一会儿再试。"""
    import urllib.error
    for attempt in range(6):
        try:
            return _fetch(info, mb)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                wait = 120 * (attempt + 1)
                print('    %s HTTP %d，%ds 后重试（第 %d 次）' % (info['key'], e.code, wait, attempt + 1), flush=True)
                time.sleep(wait)
                continue
            return info['key'], 'fail HTTP %d' % e.code
        except Exception as e:  # noqa: BLE001
            if attempt < 2:
                time.sleep(30)
                continue
            return info['key'], 'fail %s: %s' % (type(e).__name__, str(e)[:80])
    return info['key'], 'fail retries exhausted'


def _fetch(info, mb):
    import pyarrow.parquet as pq
    from remote import HttpFile
    path = os.path.join(OUT, info['key'] + '.jsonl')
    if os.path.exists(path):
        return info['key'], 'cached'
    url = first_parquet_url(info)
    if url is None:
        return info['key'], 'no-files'
    t0 = time.time()
    f = HttpFile(url, block=4 << 20, cache_blocks=24)     # 4 MB 一块：请求次数是 1 MB 块的 1/4，不容易触发限流
    pf = pq.ParquetFile(f)
    md = pf.metadata
    # 跳过公开基准样本（每种语言开头 2 MiB 文本）用过的 row group：累计压缩字节 ≥ 4 MiB 才算越过
    rg, seen = 0, 0
    while rg < md.num_row_groups and seen < 4 * MB:
        seen += md.row_group(rg).total_byte_size
        rg += 1
    rg0 = rg
    target = int(mb * MB)
    docs, total = [], 0
    while rg < md.num_row_groups and total < target:
        for text in pf.read_row_group(rg, columns=['text']).column('text').to_pylist():
            if not text:
                continue
            docs.append(text)
            total += len(text.encode('utf-8'))
        rg += 1
    if total < target // 4:
        return info['key'], 'too-little (%.1f MB in %d row groups)' % (total / MB, md.num_row_groups)
    C.write_jsonl(path, docs[:int(len(docs) * target / max(1, total))])
    return info['key'], 'ok %.0fs, fetched %.1f MB, %d docs, %.1f MB text, row groups %d-%d (skipped %d: %.1f MB compressed)' % (
        time.time() - t0, f.bytes_fetched / MB, len(docs), total / MB, rg0, rg - 1, rg0, seen / MB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mb', type=float, default=10.0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--only', default='', help='只取这些语言键（逗号分隔）')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    mp = os.path.join(OUT, 'manifest.json')
    man = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {}
    langs = [l for l in languages(99) if l['key'] not in SKIP and (not a.only or l['key'] in a.only.split(','))]
    print('languages: %d, %.0f MB each' % (len(langs), a.mb), flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for L, msg in ex.map(lambda l: fetch(l, a.mb), langs):
            info = next(x for x in langs if x['key'] == L)
            print('  %-12s %-34s %s' % (L, info['name'][:34], msg), flush=True)
            if msg.startswith('ok'):
                man[L] = {'name': info['name'], 'script': info['script'], 'subset': info['subset'], 'note': msg}
            elif msg == 'cached':
                man.setdefault(L, {'name': info['name'], 'script': info['script'], 'subset': info['subset'], 'note': 'cached'})
            json.dump(man, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('done: %d languages in manifest' % len(man))


if __name__ == '__main__':
    main()
