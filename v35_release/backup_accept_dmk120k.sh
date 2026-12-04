#!/bin/bash
# backup_accept_dmk120k.sh — dmk@120k 链的 3 个 checkpoint 异盘备份到 F:（并入 ckpt_backup_accept），CRC 复核，更新 SHA256SUMS
cd /mnt/f/OpenASH2605
SRC=/mnt/e/OpenASH_loom/accept
DST=/mnt/f/OpenASH2605/ckpt_backup_accept
for d in sft_dmk120k grpo_dmk120k grpo_dmk120k_c; do
  [ -f "$SRC/$d/model.pt" ] || { echo "missing $d"; continue; }
  mkdir -p "$DST/$d"
  if [ -f "$DST/$d/model.pt" ] && cmp -s "$SRC/$d/model.pt" "$DST/$d/model.pt"; then echo "$d already backed up"; continue; fi
  cp "$SRC/$d/model.pt" "$DST/$d/model.pt.tmp" && mv "$DST/$d/model.pt.tmp" "$DST/$d/model.pt" && echo "copied $d"
done
wsl_venv/bin/python - <<'EOF'
import sys
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity
for d in ('sft_dmk120k', 'grpo_dmk120k', 'grpo_dmk120k_c'):
    for root in ('/mnt/e/OpenASH_loom/accept', '/mnt/f/OpenASH2605/ckpt_backup_accept'):
        assert_zip_integrity('%s/%s/model.pt' % (root, d), '%s/%s' % (root.split('/')[2], d))
print('CRC OK on all 6 copies')
EOF
( cd "$DST" && sha256sum */model.pt ) > "$DST/SHA256SUMS.txt"
echo "SHA256SUMS: $(wc -l < "$DST/SHA256SUMS.txt") entries"
