# -*- coding: utf-8 -*-
"""scan_integrity.py — E: 盘全部 .pt 文件的全量 CRC 扫描（ckpt_guard.assert_zip_integrity：逐成员 CRC32）
覆盖 /mnt/e/OpenASH_loom（递归）与 /mnt/e/OpenASH_ckpt_backup_20261126（递归）。输出逐文件结果与汇总；任一损坏则退出码 1。
背景：2026-12-01 19:29 fastdata 的 SHA-256 门拦下一个 mtime 不变的损坏文件（E: 盘首次出现静默损坏）。
"""
import os
import sys
import time

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity

ROOTS = ['/mnt/e/OpenASH_loom', '/mnt/e/OpenASH_ckpt_backup_20261126']
files = []
for r in ROOTS:
    for dp, dn, fn in os.walk(r):
        for f in fn:
            if f.endswith('.pt'):
                files.append(os.path.join(dp, f))
files.sort()
print('scanning %d .pt files under %s' % (len(files), ', '.join(ROOTS)), flush=True)
ok = bad = err = 0
t_all = time.time()
for p in files:
    t0 = time.time()
    size = os.path.getsize(p)
    mt = time.strftime('%m-%d %H:%M:%S', time.localtime(os.path.getmtime(p)))
    try:
        n = assert_zip_integrity(p, p)
        ok += 1
        print('OK       %6.1fs %7.1fMB %s  %s' % (time.time() - t0, size / 1e6, mt, p.replace('/mnt/e/', 'E:/')), flush=True)
    except Exception as e:
        bad += 1
        msg = repr(e).replace('\\n', ' ')[:150]
        print('CORRUPT  %6.1fs %7.1fMB %s  %s  :: %s' % (time.time() - t0, size / 1e6, mt, p.replace('/mnt/e/', 'E:/'), msg), flush=True)
print('SCAN DONE in %.0fs: %d files, %d OK, %d CORRUPT' % (time.time() - t_all, len(files), ok, bad), flush=True)
sys.exit(1 if bad else 0)
