# -*- coding: utf-8 -*-
"""verify_tokens.py (temp) - re-hash every token file on the Windows side (native NTFS path, not the 9p mount) against manifest.json."""
import hashlib
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')
D = r'F:\OpenASH_data\ufw_zh_tokens'
man = json.load(open(os.path.join(D, 'manifest.json'), encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


bad, n = [], 0
t0 = time.time()
for i in range(1, 41):
    k = 'part-%03d' % i
    p = os.path.join(D, k + '.u16.npy')
    st = os.stat(p)
    got = sha(p)
    n += 1
    ok = (got == man[k]['u16_sha256']) and (st.st_size == 128 + man[k]['tokens'] * 2)
    if not ok:
        bad.append(k)
        print('MISMATCH %s: manifest %s | file %s | size %d (expected %d) | mtime %s' % (
            k, man[k]['u16_sha256'][:16], got[:16], st.st_size, 128 + man[k]['tokens'] * 2, time.strftime('%m-%d %H:%M:%S', time.localtime(st.st_mtime))))
print('checked %d parts in %.0f s | mismatches: %d %s' % (n, time.time() - t0, len(bad), bad))
if bad:
    k = bad[0]
    p = os.path.join(D, k + '.u16.npy')
    print('%s hashed three more times: %s' % (k, [sha(p)[:16] for _ in range(3)]))
    print('  mtime %s | ctime %s | size %d' % (time.strftime('%m-%d %H:%M:%S', time.localtime(os.stat(p).st_mtime)),
                                             time.strftime('%m-%d %H:%M:%S', time.localtime(os.stat(p).st_ctime)), os.stat(p).st_size))
    print('  neighbours: ' + ', '.join('%s mtime %s' % (f, time.strftime('%m-%d %H:%M', time.localtime(os.stat(os.path.join(D, f)).st_mtime)))
                                       for f in sorted(os.listdir(D)) if f.startswith(k)))
