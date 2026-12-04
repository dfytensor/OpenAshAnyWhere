# -*- coding: utf-8 -*-
"""scan_integrity_f.py — F: 盘仓库内全部 .pt 文件的全量 CRC 扫描（Windows 原生读取；ckpt_guard.assert_zip_integrity：逐成员 CRC32）
   覆盖 F:\\OpenASH2605（递归；跳过 .venv / wsl_venv / .git / ckpt_backup_*）。
   背景：2026-12-04 GDN@160k 基线权重（F:）被 CRC 门拦下（mtime 未变、18 个单比特翻转，全部为 bit 4）；此前只扫过 E:。
   输出：逐文件结果、汇总；任一损坏则退出码 1。只读，不修改任何文件。
"""
import os
import sys
import time
import zipfile

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, r'F:\OpenASH2605')
from ckpt_guard import assert_zip_integrity

ROOT = r'F:\OpenASH2605'
SKIP = {'.venv', 'wsl_venv', '.git', '__pycache__'}
files = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d not in SKIP and not d.startswith('ckpt_backup')]
    for f in fn:
        if f.endswith('.pt'):
            files.append(os.path.join(dp, f))
files.sort()
t0 = time.time()
ok = bad = skip = 0
total = 0
bad_list = []
for i, p in enumerate(files, 1):
    sz = os.path.getsize(p)
    total += sz
    rel = os.path.relpath(p, ROOT)
    try:
        with zipfile.ZipFile(p) as z:
            pass
    except Exception as e:
        print('[%d/%d] %-70s %8.1f MB  NOT A ZIP (%s)' % (i, len(files), rel, sz / 1e6, repr(e)[:60]), flush=True)
        skip += 1
        continue
    try:
        assert_zip_integrity(p, rel)
        ok += 1
        print('[%d/%d] %-70s %8.1f MB  OK' % (i, len(files), rel, sz / 1e6), flush=True)
    except Exception as e:
        bad += 1
        bad_list.append(rel)
        print('[%d/%d] %-70s %8.1f MB  CORRUPT: %s' % (i, len(files), rel, sz / 1e6, repr(e)[:140]), flush=True)
print()
print('SCAN F: DONE in %.0fs | files %d (%.1f GB) | OK %d | CORRUPT %d | not-zip %d' % (
    time.time() - t0, len(files), total / 1e9, ok, bad, skip))
for r in bad_list:
    print('  CORRUPT:', r)
sys.exit(1 if bad else 0)
