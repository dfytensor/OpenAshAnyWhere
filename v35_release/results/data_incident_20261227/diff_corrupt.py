# -*- coding: utf-8 -*-
"""diff_corrupt.py (temp) - characterise the silent corruption of part-001.u16.npy: byte ranges that differ from the regenerated
(verified) original, their alignment, and what the corrupt bytes look like."""
import sys

sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

GOOD = r'F:\OpenASH_data\_regen_tokens\part-001.u16.npy'
BAD = r'F:\OpenASH_loom_archive\_corrupt_20261227\part-001.u16.npy.corrupt'
a = np.load(GOOD, mmap_mode='r')
b = np.load(BAD, mmap_mode='r')
print('shapes', a.shape, b.shape, '| dtype', a.dtype, '| header 128 bytes')
ag, bg = np.fromfile(GOOD, dtype=np.uint8, count=128), np.fromfile(BAD, dtype=np.uint8, count=128)
print('npy headers identical:', bool((ag == bg).all()))
CH = 1 << 24
runs, ndiff = [], 0
for s in range(0, a.size, CH):
    e = min(a.size, s + CH)
    ne = np.flatnonzero(np.asarray(a[s:e]) != np.asarray(b[s:e]))
    if ne.size:
        ndiff += int(ne.size)
        idx = ne + s
        breaks = np.flatnonzero(np.diff(idx) > 1)
        start, prev = 0, None
        for br in list(breaks) + [idx.size - 1]:
            lo, hi = int(idx[start]), int(idx[br])
            if prev is not None:
                pass
            runs.append((lo, hi))
            if br != idx.size - 1:
                start = br + 1
            prev = br
print('differing tokens (uint16): %d of %d (%.3f ppm) | in bytes: %d' % (ndiff, a.size, ndiff / a.size * 1e6, ndiff * 2))
print('contiguous runs: %d' % len(runs))
for lo, hi in runs[:40]:
    print('  tokens [%d, %d] (%d tokens) | byte offset %d..%d | token %% 2048 = %d | %% 512 = %d' % (
        lo, hi, hi - lo + 1, 128 + 2 * lo, 128 + 2 * hi + 1, lo % 2048, lo % 512))
if len(runs) > 40:
    print('  ... %d more' % (len(runs) - 40))
lo, hi = runs[0][0], runs[-1][1]
print('span of the damage: tokens %d..%d (%d tokens = %.1f KB), i.e. %.4f%% of the file' % (lo, hi, hi - lo + 1, (hi - lo + 1) * 2 / 1024, (hi - lo + 1) / a.size * 100))
d = np.flatnonzero(np.asarray(a[lo:hi + 1]) != np.asarray(b[lo:hi + 1])) + lo
for i in d[:12]:
    print('  token %d: good %5d -> corrupt %5d | xor %5d' % (i, int(a[i]), int(b[i]), int(a[i]) ^ int(b[i])))
vals_bad, cnt_bad = np.unique(np.asarray(b[lo:hi + 1])[np.asarray(a[lo:hi + 1]) != np.asarray(b[lo:hi + 1])], return_counts=True)
top = np.argsort(-cnt_bad)[:8]
print('most common corrupt values:', [(int(vals_bad[i]), int(cnt_bad[i])) for i in top])
print('distinct xor values: %d | single-bit xors: %d of %d' % (
    len(np.unique(np.asarray(a[lo:hi + 1])[np.asarray(a[lo:hi + 1]) != np.asarray(b[lo:hi + 1])] ^ np.asarray(b[lo:hi + 1])[np.asarray(a[lo:hi + 1]) != np.asarray(b[lo:hi + 1])])),
    int(sum(1 for x in np.asarray(a[lo:hi + 1])[np.asarray(a[lo:hi + 1]) != np.asarray(b[lo:hi + 1])] ^ np.asarray(b[lo:hi + 1])[np.asarray(a[lo:hi + 1]) != np.asarray(b[lo:hi + 1])] if bin(x).count('1') == 1)), int(d.size)))
print('max token id in the damaged region: good %d | corrupt %d (vocabulary 23,004)' % (int(max(a[lo:hi + 1])), int(max(b[lo:hi + 1]))))
