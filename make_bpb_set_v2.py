# -*- coding: utf-8 -*-
"""make_bpb_set_v2.py - the same 512 held-out docs as make_bpb_set.py (identical text and bytes), with OpenASHVoc2 ids.
Output: F:\\OpenASH_data\\bpb_set_v2.jsonl  ({text, bytes, ids}). Run with openashvoc2\\.venv\\Scripts\\python.exe."""
import argparse
import json
import sys

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, r'F:\OpenASH2605\openashvoc2')
from openashvoc2.tokenizer import OpenASHVoc2   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--artifact', default=r'F:\OpenASH2605\openashvoc2\artifacts\u16')
a = ap.parse_args()
SRC = r'F:\OpenASH_data\ultrafineweb_zh\ultrafineweb-zh-part-010-of-256.parquet'
OUT = r'F:\OpenASH_data\bpb_set_v2.jsonl'
N, MAX_CHARS, MIN_CHARS = 512, 1500, 200
voc = OpenASHVoc2(a.artifact)
texts = pq.ParquetFile(SRC).read_row_group(3, columns=['content']).column('content').to_pylist()
cand = [t for t in texts if len(t) >= MIN_CHARS]
stride = max(1, len(cand) // N)
picked = cand[::stride][:N]
old = [json.loads(l_) for l_ in open(r'F:\OpenASH_data\bpb_set.jsonl', encoding='utf-8')]
assert len(old) == len(picked) and all(o['text'] == t[:MAX_CHARS] for o, t in zip(old, picked)), 'doc selection differs from the legacy BPB set'
tot_b = tot_t = 0
bad_rt = 0
with open(OUT, 'w', encoding='utf-8') as f:
    for t in picked:
        t = t[:MAX_CHARS]
        ids = voc.encode(t)
        assert max(ids) < voc.vocab_size <= 65536
        if voc.decode(ids) != t:
            bad_rt += 1
        tot_b += len(t.encode('utf-8'))
        tot_t += len(ids)
        f.write(json.dumps({'text': t, 'bytes': len(t.encode('utf-8')), 'ids': ids}, ensure_ascii=False) + '\n')
old_t = sum(len(o['ids']) for o in old)
print('BPB set v2: %d docs | %d bytes | %d tokens with OpenASHVoc2 | %.3f bytes/token | legacy: %d tokens, %.3f bytes/token (%+.1f%% tokens) | roundtrip failures %d' % (
    len(picked), tot_b, tot_t, tot_b / tot_t, old_t, tot_b / old_t, 100.0 * (tot_t / old_t - 1), bad_rt))
