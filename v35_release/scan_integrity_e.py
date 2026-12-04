# -*- coding: utf-8 -*-
"""scan_integrity_e.py — E: 盘全部 .pt 文件的全量 CRC 扫描（Windows 原生读取；ckpt_guard.assert_zip_integrity：逐成员 CRC32）
   覆盖 E:\\OpenASH_loom（递归）与 E:\\OpenASH_ckpt_backup_20261126（递归）。只读，不修改任何文件。
   背景：E: 的 fastdata 缓存四次被 SHA-256 门拦下（全部为 bit-4 单比特翻转）；2026-12-03 之后 E: 新增了 dmk@160k / dsb@80k / 验收链等 checkpoint。
"""
import os
import sys
import time
import zipfile

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, r'F:\OpenASH2605')
from ckpt_guard import assert_zip_integrity

ROOTS = [r'E:\OpenASH_loom', r'E:\OpenASH_ckpt_backup_20261126']
files = []
for r in ROOTS:
    for dp, dn, fn in os.walk(r):
        for f in fn:
            if '.pt' in f and '.CORRUPT' not in f:      # 含 model.pt / *.pt.tmp / resume_latest.pt / flat 缓存；已隔离的坏件不重读
                files.append(os.path.join(dp, f))
files = sorted(set(files))
t0 = time.time()
ok = bad = other = 0
total = 0
bad_list, other_list = [], []
for i, p in enumerate(files, 1):
    sz = os.path.getsize(p)
    total += sz
    rel = p
    try:
        with zipfile.ZipFile(p) as z:
            pass
    except Exception:
        # 隔离的损坏件 / 非 zip：只登记，不计入损坏统计（它们本就是已知的坏件或 flat 缓存）
        other += 1
        other_list.append(rel)
        continue
    try:
        assert_zip_integrity(p, rel)
        ok += 1
        print('[%d/%d] %-78s %8.1f MB  OK' % (i, len(files), rel, sz / 1e6), flush=True)
    except Exception as e:
        bad += 1
        bad_list.append(rel)
        print('[%d/%d] %-78s %8.1f MB  CORRUPT: %s' % (i, len(files), rel, sz / 1e6, repr(e)[:140]), flush=True)
print()
print('SCAN E: DONE in %.0fs | files %d (%.1f GB) | OK %d | CORRUPT %d | not-zip/known-bad %d' % (
    time.time() - t0, len(files), total / 1e9, ok, bad, other))
for r in bad_list:
    print('  CORRUPT:', r)
for r in other_list:
    print('  not-zip / quarantined:', r)
sys.exit(1 if bad else 0)
