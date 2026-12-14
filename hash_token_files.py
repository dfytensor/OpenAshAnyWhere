# -*- coding: utf-8 -*-
"""hash_token_files.py — 给已生成的 token 文件登记 SHA-256（写进 manifest.json 的 u16_sha256 / off_sha256），
之后 ufw_data.UFWCorpus 每次加载都按它校验。幂等：已登记且一致的条目不动。运行环境：任意带 numpy 的 Python。
用法：python hash_token_files.py [--dir F:\\OpenASH_data\\ufw_zh_tokens]"""
import argparse
import hashlib
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def sha256_file(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument('--dir', default=r'F:\OpenASH_data\ufw_zh_tokens')
a = ap.parse_args()
mp = os.path.join(a.dir, 'manifest.json')
man = json.load(open(mp, encoding='utf-8'))
for key in sorted(man):
    stem = os.path.join(a.dir, key)
    for suffix, field in (('.u16.npy', 'u16_sha256'), ('.off.npy', 'off_sha256')):
        p = stem + suffix
        if not os.path.exists(p):
            print('%s%s MISSING' % (key, suffix))
            continue
        old = man[key].get(field)
        new = sha256_file(p)
        if old and old != new:
            print('%s%s CHANGED since it was recorded (expected %s, got %s) !!' % (key, suffix, old[:16], new[:16]))
            sys.exit(1)
        man[key][field] = new
        print('%s %s %s %s' % (key, suffix, 'verified' if old else 'recorded', new[:16]))
json.dump(man, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('total tokens: %d | parts: %d' % (sum(m.get('tokens', 0) for m in man.values()), len(man)))
