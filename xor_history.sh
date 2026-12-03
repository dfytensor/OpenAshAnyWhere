#!/bin/bash
# xor_history.sh — 历次损坏取证里的翻转比特是否都是 0x10（bit 4）
cd /mnt/f/OpenASH2605
echo "=== files with earlier forensic diffs ==="
ls -la cmp_flat*_diff.txt cmp_flat*.out corrupt_extent.out check_flip.out 2>/dev/null | cut -c1-100
for f in cmp_flat2_diff.txt cmp_flat_diff.txt cmp_flat.out; do
  [ -f "$f" ] || continue
  echo "=== $f: first lines (cmp -l: offset(octal) good(octal) corrupt(octal)) ==="
  head -12 "$f"
  echo "--- xor per differing byte ---"
  awk 'NF>=3 {g=strtonum("0" $2); c=strtonum("0" $3); x=xor(g,c); printf "offset=%d good=%02x corrupt=%02x xor=%02x\n", strtonum("0" $1)-1, g, c, x}' "$f" | head -20
done
echo "=== corrupt_extent.py / check_flip.py outputs ==="
ls *.out 2>/dev/null | grep -i -E "corrupt|flip|extent" | head
for f in $(ls *.out 2>/dev/null | grep -i -E "corrupt|flip|extent" | head -4); do echo "--- $f ---"; grep -i -E "xor|bit|offset|flip|differ" "$f" | head -8; done
