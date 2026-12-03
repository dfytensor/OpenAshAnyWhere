#!/bin/bash
# backup_flagship.sh — 旗舰 dmk@160k 的异盘备份（E: → F:），两份都过 CRC，并记录 SHA-256（Windows 原生读一遍、WSL 读一遍）
cd /mnt/f/OpenASH2605
SRC=/mnt/e/OpenASH_loom/full_v53dmk_160k
DST=/mnt/f/OpenASH2605/full_v53dmk_160k
mkdir -p "$DST"
echo "tracked by git? -> $(git check-ignore -q full_v53dmk_160k/model.pt && echo 'ignored (safe to place here)' || echo 'NOT ignored - check .gitignore before adding')"
for f in model.pt model_step120000.pt train_log.json; do
  [ -f "$SRC/$f" ] || { echo "missing $SRC/$f"; continue; }
  [ -f "$DST/$f" ] && [ "$(stat -c %s "$SRC/$f")" = "$(stat -c %s "$DST/$f")" ] && { echo "$f already copied"; continue; }
  cp "$SRC/$f" "$DST/$f.tmp" && mv "$DST/$f.tmp" "$DST/$f" && echo "copied $f"
done
wsl_venv/bin/python - <<'EOF'
import sys
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity
for f in ('model.pt', 'model_step120000.pt'):
    for d in ('/mnt/e/OpenASH_loom/full_v53dmk_160k', '/mnt/f/OpenASH2605/full_v53dmk_160k'):
        assert_zip_integrity('%s/%s' % (d, f), '%s/%s' % (d.split('/')[2], f))
print('CRC OK on both copies')
EOF
echo "=== sha256 (WSL read) ==="
sha256sum "$SRC/model.pt" "$DST/model.pt" "$SRC/model_step120000.pt" "$DST/model_step120000.pt" | tee flagship_sha256.txt
