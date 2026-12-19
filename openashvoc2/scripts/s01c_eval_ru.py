# -*- coding: utf-8 -*-
"""s01c_eval_ru.py — 从俄文维基分片的后续 row group 里切一个留出集 eval_ru（统计语料只用了前 7 个 row group，零重叠）。

用法：  .venv\\Scripts\\python.exe scripts\\s01c_eval_ru.py [--chars 800000] [--skip-rg 7]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chars', type=int, default=800_000)
    ap.add_argument('--skip-rg', type=int, default=7, help='跳过前几个 row group（统计语料用过的）')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import pyarrow.parquet as pq
    src = os.path.join(C.DATA, 'ext', 'ruwiki_20231101_train-00002.parquet')
    pf = pq.ParquetFile(src)
    docs, tot, rg = [], 0, a.skip_rg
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
    path = os.path.join(C.DATA, 'eval_ru.jsonl')
    C.write_jsonl(path, docs)
    man_p = os.path.join(C.DATA, 'manifest.json')
    man = json.load(open(man_p, encoding='utf-8'))
    man['eval']['ru'] = {'docs': len(docs), 'chars': tot, 'path': path,
                         'note': 'ru wiki 20231101 shard-02 row groups %d–%d（统计语料只用前 %d 个）' % (a.skip_rg, rg - 1, a.skip_rg)}
    json.dump(man, open(man_p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('eval_ru: %d docs, %d chars (row groups %d–%d) -> %s' % (len(docs), tot, a.skip_rg, rg - 1, path))


if __name__ == '__main__':
    main()
