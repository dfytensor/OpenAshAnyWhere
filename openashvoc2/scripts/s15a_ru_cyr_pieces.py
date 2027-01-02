# -*- coding: utf-8 -*-
"""s15a_ru_cyr_pieces.py — 在 ru 统计语料（data/stats 的 ru 分片，与留出集 / eval 零重叠）上训练一个 ByteLevel BPE
（默认 16,000，use_regex=False，与 s07 的同语料 BPE 同设置），把词表里的西里尔词条按语料频次排序，
写到 data/bpb/head_cache/ru_cyr_freq_bpe16k.json，给 s15_make_bpb_head.py --cyr-source bpe16k 用。

    .venv\\Scripts\\python.exe -X utf8 scripts\\s15a_ru_cyr_pieces.py 16000
"""
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from openashvoc2 import corpus as C  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
import s15_make_bpb_head as M  # noqa: E402

V = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
CACHE = M.CACHE
text_path = os.path.join(C.DATA, 'ru_bpe_train.txt')
t0 = time.time()
if not os.path.exists(text_path):
    docs = []
    for sh in C.stat_shards('ru'):
        for d in C.iter_jsonl(sh):
            docs.append(d['text'])
    with open(text_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(docs))
    print('ru stats: %d docs, %.1fM chars, %d shards' % (len(docs), sum(len(x) for x in docs) / 1e6, len(C.stat_shards('ru'))), flush=True)
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
tok.decoder = decoders.ByteLevel()
tok.train([text_path], trainers.BpeTrainer(vocab_size=V, special_tokens=[], show_progress=False,
                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
vocab = tok.get_vocab()
inv = {i: t for t, i in vocab.items()}
u2b = M._u2b()
dc = {}


def dec(i):
    if i not in dc:
        try:
            dc[i] = b''.join(u2b[ch] for ch in inv[i]).decode('utf-8')
        except Exception:
            dc[i] = None
    return dc[i]


cnt = Counter()
with open(text_path, encoding='utf-8') as f:
    for line in f:
        for i in tok.encode(line).ids:
            cnt[i] += 1
rows = []
for i, c in cnt.items():
    s = dec(i)
    if s and M.has_cyr(s) and len(s) <= 20:
        rows.append({'text': s, 'count': c, 'len': len(s)})
rows.sort(key=lambda r: (-r['count'], r['text']))
out = os.path.join(CACHE, 'ru_cyr_freq_bpe%dk.json' % (V // 1000))
json.dump({'tokens': rows,
           'note': 'ByteLevel BPE vocab %d trained on ru stats corpus (zero overlap with eval), use_regex=False; '
                   'cyr tokens ranked by corpus frequency' % V}, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
tok.save(os.path.join(CACHE, 'ru_bpe%dk_tokenizer.json' % (V // 1000)))
tot = sum(r['count'] for r in rows)
print('BPE %d trained %.0fs | vocab %d | cyr tokens %d (occurrences %d) | top: %s' % (
    V, time.time() - t0, tok.get_vocab_size(), len(rows), tot, [(r['text'], r['count']) for r in rows[:15]]), flush=True)
for k in (4000, 6000, 8000, 10000, 12000):
    if k <= len(rows):
        occ = sum(r['count'] for r in rows[:k])
        by = sum(r['count'] * len(r['text'].encode('utf-8')) for r in rows[:k])
        print('  top %5d cyr pieces cover %d occurrences, avg %.2f bytes/piece' % (k, occ, by / occ), flush=True)
