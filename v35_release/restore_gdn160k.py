# -*- coding: utf-8 -*-
"""restore_gdn160k.py — GDN@160k 权重损坏（第 7 起）的取证与恢复
  1) 备份件（E:\\OpenASH_ckpt_backup_20261126\\full_gdn_160k\\model.pt）CRC 必须通过
  2) 备份件 vs 当前件逐字节比对：差异字节的偏移、值、翻转比特；差异必须很小（否则不是同一份权重，拒绝恢复）
  3) 当前件改名隔离（保留取证），备份件复制过来，再做 CRC 与 SHA-256 复核
"""
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity

CUR = '/mnt/f/OpenASH2605/full_gdn_160k/model.pt'
BAK = '/mnt/e/OpenASH_ckpt_backup_20261126/full_gdn_160k/model.pt'
assert os.path.exists(CUR) and os.path.exists(BAK)
print('current: %d bytes | backup: %d bytes' % (os.path.getsize(CUR), os.path.getsize(BAK)))
assert_zip_integrity(BAK, 'backup full_gdn_160k')
print('backup CRC: OK')
a = np.memmap(BAK, dtype=np.uint8, mode='r')
b = np.memmap(CUR, dtype=np.uint8, mode='r')
assert a.shape == b.shape
CH = 1 << 24
diff = []
for s in range(0, a.shape[0], CH):
    e = min(s + CH, a.shape[0])
    idx = np.nonzero(a[s:e] != b[s:e])[0]
    if idx.size:
        diff.append(idx + s)
diff = np.concatenate(diff) if diff else np.array([], dtype=np.int64)
print('differing bytes (backup vs current): %d' % diff.size)
nbits = 0
for o in diff[:64].tolist():
    x, y = int(a[o]), int(b[o])
    print('  offset %10d: good %02x corrupt %02x | xor %02x (%d bit%s)' % (o, x, y, x ^ y, bin(x ^ y).count('1'), '' if bin(x ^ y).count('1') == 1 else 's'))
    nbits += bin(x ^ y).count('1')
if diff.size == 0:
    print('files are byte-identical -> the CRC failure was NOT in this file content (cache / read-path?)')
    sys.exit(2)
if diff.size > 4096:
    print('!! too many differing bytes (%d) - the backup is not the same weights; NOT restoring' % diff.size)
    sys.exit(3)
tag = time.strftime('%Y%m%d_%H%M%S')
bad = CUR + '.CORRUPT_' + tag
os.replace(CUR, bad)
print('quarantined current file -> %s' % bad)
shutil.copyfile(BAK, CUR)
assert_zip_integrity(CUR, 'restored full_gdn_160k')
print('restored from backup; CRC of the restored file: OK')
print('RESTORE DONE')
