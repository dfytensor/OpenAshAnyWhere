#!/bin/bash
# backup_accept.sh — 验收链的 9 个 checkpoint（dms / GDN / dmk 的 SFT 与 GRPO）从 E: 异盘备份到 F:，两份都过 CRC，记录 SHA-256
cd /mnt/f/OpenASH2605
SRC=/mnt/e/OpenASH_loom/accept
DST=/mnt/f/OpenASH2605/ckpt_backup_accept
mkdir -p "$DST"
echo "ignored by git? -> $(git check-ignore -q ckpt_backup_accept/x.pt && echo yes || echo NO)"
for d in sft_dmk160k grpo_dmk160k grpo_dmk160k_c sft_dms160k grpo_dms160k grpo_dms160k_c sft_gdn320k grpo_gdn320k grpo_gdn320k_c; do
  [ -f "$SRC/$d/model.pt" ] || { echo "missing $d"; continue; }
  mkdir -p "$DST/$d"
  if [ -f "$DST/$d/model.pt" ] && [ "$(stat -c %s "$SRC/$d/model.pt")" = "$(stat -c %s "$DST/$d/model.pt")" ] && cmp -s "$SRC/$d/model.pt" "$DST/$d/model.pt"; then
    echo "$d already backed up (identical)"; continue
  fi
  cp "$SRC/$d/model.pt" "$DST/$d/model.pt.tmp" && mv "$DST/$d/model.pt.tmp" "$DST/$d/model.pt" && echo "copied $d"
done
wsl_venv/bin/python - <<'EOF'
import sys
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity
for d in ('sft_dmk160k', 'grpo_dmk160k', 'grpo_dmk160k_c', 'sft_dms160k', 'grpo_dms160k', 'grpo_dms160k_c', 'sft_gdn320k', 'grpo_gdn320k', 'grpo_gdn320k_c'):
    for root in ('/mnt/e/OpenASH_loom/accept', '/mnt/f/OpenASH2605/ckpt_backup_accept'):
        assert_zip_integrity('%s/%s/model.pt' % (root, d), '%s/%s' % (root.split('/')[2], d))
print('CRC OK on all 18 copies')
EOF
( cd "$DST" && sha256sum */model.pt ) | tee "$DST/SHA256SUMS.txt" | cut -c1-16,65-
