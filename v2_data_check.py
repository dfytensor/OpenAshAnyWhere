# -*- coding: utf-8 -*-
"""v2_data_check.py - independent content check of the OpenASHVoc2 token files against the source parquet.
Run with openashvoc2\\.venv\\Scripts\\python.exe -X utf8."""
import bisect
import json
import sys
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, r'F:\OpenASH2605\openashvoc2')
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
D = r'F:\OpenASH_data\ufw_zh_tokens_v2'
SRC = r'F:\OpenASH_data\ultrafineweb_zh\ultrafineweb-zh-part-%03d-of-256.parquet'
MAX_DOC = 8192
t0 = time.time()
man = json.load(open(D + r'\manifest.json', encoding='utf-8'))
print('manifest tokenizer: %s' % json.dumps(man.get('tokenizer'), ensure_ascii=False))
sp = json.load(open(D + r'\_tokenizer_u16\special.json', encoding='utf-8'))
print('special.json: %s' % json.dumps(sp, ensure_ascii=False)[:300])
voc = OpenASHVoc2(D + r'\_tokenizer_u16')
# special tokens occupy ids [0, S): <|pad|>=0 ... <|unk|>=10 (tokenizer.py header); real corpus tokens must never use them
special = list(range(voc.S))
print('special ids: %d of them ([0, %d)); unk id = %d' % (len(special), voc.S - 1, voc.unk))
tot_tok = 0
g = np.random.default_rng(7)
for idx in range(1, 11):
    key = 'part-%03d' % idx
    m = man[key]
    u = np.load(D + r'\%s.u16.npy' % key, mmap_mode='r')
    off = np.load(D + r'\%s.off.npy' % key)
    assert man[key].get('u16_sha256'), 'no recorded sha256 for %s' % key
    assert int(off[-1]) == u.size == m['tokens'], 'offset/size mismatch in %s' % key
    assert len(off) - 1 == m['docs'], 'doc count mismatch in %s' % key
    samp = np.asarray(u[g.integers(0, u.size, 2_000_000)])
    n_spec = int((samp < voc.S).sum())
    n_unk = int((samp == voc.unk).sum())
    tot_tok += u.size
    line = '%s: %d tokens | %d docs | max id in 2M sampled %d | special ids in 2M sampled %d (unk %d) | %.2f tok/char' % (
        key, u.size, len(off) - 1, int(samp.max()), n_spec, n_unk, m['tokens_per_char'])
    if idx in (1, 9, 10):
        pf = pq.ParquetFile(SRC % idx)
        starts, rgs, arrs, ne_list, n_empty = [], [], [], [], 0
        doc = 0
        for rg in range(m['row_groups']):
            arr = pf.read_row_group(rg, columns=['content']).column('content').combine_chunks()
            ln = pc.fill_null(pc.utf8_length(arr), 0).to_numpy(zero_copy_only=False)
            ne = np.flatnonzero(ln > 0)
            n_empty += ln.size - ne.size
            starts.append(doc)
            rgs.append(rg)
            arrs.append(arr)
            ne_list.append(ne)
            doc += ne.size
        assert doc == len(off) - 1, 'doc mapping mismatch: %d non-empty texts vs %d tokenized docs' % (doc, len(off) - 1)
        pick = g.choice(doc, 600, replace=False)
        bad = trunc = 0
        nb = nt = n_single = 0
        for d in pick:
            k = bisect.bisect_right(starts, int(d)) - 1
            t = arrs[k][int(ne_list[k][d - starts[k]])].as_py()
            ids = np.asarray(u[off[d]:off[d + 1]], dtype=np.uint32).tolist()
            dec = voc.decode(ids)
            nb += len(dec.encode('utf-8'))
            nt += len(ids)
            n_single += sum(1 for i in ids if len(voc.decode([i])) <= 1)
            if len(ids) >= MAX_DOC:
                trunc += 1
            if not t.startswith(dec):
                bad += 1
                if bad <= 3:
                    print('   MISMATCH doc %d: src %r | dec %r' % (d, t[:40], dec[:40]))
        line += ' || %d parquet rows (%d empty) | 600 sampled docs: mismatches %d | hit the 8192 cap %d | %.3f bytes/token | single-char tokens %.1f%%' % (
            doc + n_empty, n_empty, bad, trunc, nb / max(1, nt), 100.0 * n_single / max(1, nt))
        del arrs
    print(line, flush=True)
print('total tokens (parts 1-10): %d | legacy parts 1-10: 5,697,448,609 | ratio %.4f | %.0f s' % (
    tot_tok, tot_tok / 5697448609, time.time() - t0))
