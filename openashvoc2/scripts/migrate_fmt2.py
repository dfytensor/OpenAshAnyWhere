# -*- coding: utf-8 -*-
"""migrate_fmt2.py — 把 format=1 的产物（tail_len.npy 为码点长度）升级为 format=2（字节长度）。
s04 早期版本写出的产物需要这个转换；之后由 vocab_build 直接写出 format=2。
用法：  .venv\\Scripts\\python.exe scripts\\migrate_fmt2.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

for name in sorted(os.listdir(C.ARTIFACTS)):
    d = os.path.join(C.ARTIFACTS, name)
    mp = os.path.join(d, 'meta.json')
    if not os.path.exists(os.path.join(d, 'tail.bin')) or not os.path.exists(mp):
        continue
    meta = json.load(open(mp, encoding='utf-8'))
    if meta.get('format', 1) >= 2:
        print('%-12s already format %s' % (name, meta['format']))
        continue
    blob = open(os.path.join(d, 'tail.bin'), 'rb').read()
    lens = np.load(os.path.join(d, 'tail_len.npy'))
    off = np.zeros(len(lens) + 1, np.int64)
    np.cumsum(lens.astype(np.int64), out=off[1:])
    text = blob.decode('utf-8')
    assert off[-1] == len(text)
    blens = np.fromiter((len(text[off[i]:off[i + 1]].encode('utf-8')) for i in range(len(lens))), np.uint32, len(lens))
    assert int(blens.sum()) == len(blob)
    np.save(os.path.join(d, 'tail_len.npy'), blens)
    meta['format'] = 2
    json.dump(meta, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('%-12s migrated to format 2 (%d entries, blob %d bytes)' % (name, len(lens), len(blob)))
