#!/bin/bash
# cmp_flat.sh — 比对损坏的 flat 缓存与重建后的缓存：差异字节数、位置分布、位翻转模式（需在重建完成后运行）
BAD=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt
GOOD=/mnt/e/OpenASH_loom/fastdata_rebuild/stream_c25cb8320d35846f.pt
cd /mnt/f/OpenASH2605
ls -la "$BAD" "$GOOD" | cut -c1-110
cmp -l "$BAD" "$GOOD" > cmp_flat_diff.txt 2>&1; echo "cmp exit=$? (1 = differ) | differing bytes: $(wc -l < cmp_flat_diff.txt)"
wsl_venv/bin/python - <<'EOF'
import collections
lines = open('/mnt/f/OpenASH2605/cmp_flat_diff.txt').read().split('\n')
rows = []
for ln in lines:
    p = ln.split()
    if len(p) == 3:
        rows.append((int(p[0]) - 1, int(p[1], 8), int(p[2], 8)))      # cmp 偏移从 1 起；八进制值
print('differing bytes: %d' % len(rows))
if rows:
    offs = [r[0] for r in rows]
    print('offset range: %d .. %d (file size 2859539054); first at %.1f%% of file' % (offs[0], offs[-1], offs[0] / 2859539054 * 100))
    # 聚类：相邻差异间隔 > 65536 视为新一簇
    clusters = [[rows[0]]]
    for r in rows[1:]:
        if r[0] - clusters[-1][-1][0] > 65536:
            clusters.append([r])
        else:
            clusters[-1].append(r)
    print('clusters (gap > 64KB): %d' % len(clusters))
    for c in clusters[:12]:
        o0, o1 = c[0][0], c[-1][0]
        bits = [bin(b ^ g).count('1') for _, b, g in c]
        print('  cluster: %d bytes, offsets %d..%d (span %d) | start %% 512 = %d, %% 4096 = %d | bit flips per byte: %s'
              % (len(c), o0, o1, o1 - o0 + 1, o0 % 512, o0 % 4096, dict(collections.Counter(bits))))
    bits_all = [bin(b ^ g).count('1') for _, b, g in rows]
    print('bit flips per differing byte (all): %s | total flipped bits: %d' % (dict(collections.Counter(bits_all)), sum(bits_all)))
    print('first 6 rows (offset, bad byte, good byte): %s' % [(o, hex(b), hex(g)) for o, b, g in rows[:6]])
EOF
