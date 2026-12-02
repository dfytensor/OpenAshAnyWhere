# -*- coding: utf-8 -*-
"""restore_fastdata.py — 用重建的 flat 缓存替换损坏的那份，恢复默认缓存目录可用
坏文件改名保留（取证用，带 CORRUPT 前缀，fastdata 不会再引用它）。"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
MAIN = '/mnt/e/OpenASH_loom/fastdata'
REB = '/mnt/e/OpenASH_loom/fastdata_rebuild'
NAME = 'stream_c25cb8320d35846f.pt'
bad = os.path.join(MAIN, NAME)
good = os.path.join(REB, NAME)
keep = os.path.join(MAIN, 'CORRUPT_' + NAME)
idx_main = json.load(open(os.path.join(MAIN, 'index.json'), encoding='utf-8'))
idx_reb = json.load(open(os.path.join(REB, 'index.json'), encoding='utf-8'))
for k, ent in idx_reb.items():
    assert ent['flat'] == good, ent['flat']
    ent['flat'] = bad
    idx_main[k] = ent
    print('index entry updated:', k, '| flat_sha256', ent['flat_sha256'][:16], '| raw_sha256', ent.get('raw_sha256', '-')[:16])
if os.path.exists(bad):
    assert not os.path.exists(keep)
    os.replace(bad, keep)
    print('corrupt file kept as', keep)
os.replace(good, bad)
print('rebuilt file moved to', bad, '| size', os.path.getsize(bad))
tmp = os.path.join(MAIN, 'index.json.tmp')
json.dump(idx_main, open(tmp, 'w', encoding='utf-8'), indent=1)
os.replace(tmp, os.path.join(MAIN, 'index.json'))
if not os.listdir(REB):
    os.rmdir(REB)
    print('empty rebuild dir removed')
for f in sorted(os.listdir(MAIN)):
    print('  %-44s %d' % (f, os.path.getsize(os.path.join(MAIN, f))))
