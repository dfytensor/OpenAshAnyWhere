#!/bin/bash
# cmp_flat3.sh — 第四份损坏件取证：重建后（校验通过）的新件 vs CORRUPT_20261203_040339（02:28 写入、mtime 未变、内容改变）
#   1) 逐字节比对：差异字节的偏移、新旧值、翻转的比特；按 int64 解释为 token
#   2) 误写假说：损坏字节是否等于同时段写到 E: 的其它文件（续训档）在同一偏移处的内容
cd /mnt/f/OpenASH2605
NEW=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt
BAD=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt.CORRUPT_20261203_040339
RES=/mnt/e/OpenASH_loom/full_v53dmk_160k/resume_latest.pt
[ -f "$NEW" ] && [ -f "$BAD" ] || { echo "missing file"; exit 1; }
wsl_venv/bin/python - "$NEW" "$BAD" "$RES" <<'EOF'
import sys, os, numpy as np
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
new, bad, res = sys.argv[1:4]
a = np.memmap(new, dtype=np.uint8, mode='r')
b = np.memmap(bad, dtype=np.uint8, mode='r')
assert a.shape == b.shape, (a.shape, b.shape)
CH = 1 << 26
diff = []
for s in range(0, a.shape[0], CH):
    e = min(s + CH, a.shape[0])
    idx = np.nonzero(a[s:e] != b[s:e])[0]
    if idx.size:
        diff.append(idx + s)
diff = np.concatenate(diff) if diff else np.array([], dtype=np.int64)
print('file bytes %d | differing bytes: %d' % (a.shape[0], diff.size))
if diff.size == 0:
    sys.exit(0)
offs = diff.tolist()
print('offset span: %d .. %d (%d bytes) | clusters (gap>64B): %d' % (offs[0], offs[-1], offs[-1] - offs[0] + 1, 1 + sum(1 for i in range(1, len(offs)) if offs[i] - offs[i - 1] > 64)))
r = np.memmap(res, dtype=np.uint8, mode='r') if os.path.exists(res) else None
nbits = 0
same_as_res = 0
toks = {}
for o in offs:
    x, y = int(a[o]), int(b[o])
    x ^= y
    nb = bin(x).count('1')
    nbits += nb
    rv = int(r[o]) if r is not None and o < r.shape[0] else None
    same_as_res += int(rv == y and rv is not None)
    toks.setdefault(o // 8, []).append(o)
    print('  offset %11d: good %02x corrupt %02x | xor %02x (%d bit%s) | resume_latest.pt byte here: %s' % (o, int(a[o]), int(b[o]), x, nb, '' if nb == 1 else 's', ('%02x' % rv) if rv is not None else 'n/a'))
print('total flipped bits: %d | differing bytes: %d | corrupt bytes equal to resume file at the same offset: %d' % (nbits, len(offs), same_as_res))
for t, os_ in sorted(toks.items()):
    lo = t * 8
    g = a[lo:lo + 8].view('<i8')[0] if hasattr(a[lo:lo + 8], 'view') else int.from_bytes(bytes(a[lo:lo + 8]), 'little', signed=True)
    c = int.from_bytes(bytes(b[lo:lo + 8]), 'little', signed=True)
    print('token[%d]: good %d -> corrupt %d (vocab 23004; valid: good=%s corrupt=%s)' % (t, g, c, 0 <= g < 23004, 0 <= c < 23004))
EOF
