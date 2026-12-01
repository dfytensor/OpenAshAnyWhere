#!/bin/bash
# hash_repeat.sh — 反复哈希同一文件，判断"盘上内容变了"还是"读取不可靠"
F=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt
C=/mnt/e/OpenASH_loom/fastdata/CORRUPT_stream_c25cb8320d35846f.pt
echo "now: $(date '+%F %T')"
echo "=== file stat ==="; stat -c '%s bytes | mtime %y | ctime %z' "$F"
echo "=== rebuilt-in-place file: 4 x sha256 (WSL) ==="
for i in 1 2 3 4; do sha256sum "$F" | cut -c1-32; done
echo "=== drop WSL page cache, hash again ==="; sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null && echo "dropped" || echo "drop_caches not permitted"
sha256sum "$F" | cut -c1-32
echo "=== CORRUPT_ file: 2 x sha256 (WSL) ==="
for i in 1 2; do sha256sum "$C" | cut -c1-32; done
echo "=== dmesg tail (I/O errors) ==="; dmesg 2>/dev/null | tail -3 | cut -c1-140
