#!/bin/bash
# install_dmuon_wsl.sh — DMuon（纯 Python 包）接入 WSL 训练 venv：
#   包放在 WSL 本地文件系统 /root/dmuon_pkg/dmuon（ext4；/mnt/f 是 9p，几百个小文件首次导入要 90–110 秒），
#   用 site-packages 里的 .pth 挂进来；不编译可选 CUDA 扩展。幂等，可重复执行。
#   记录溯源：来源路径、版本、整棵包的 sha256。若本地副本丢失（WSL 重装），train_ab.py 会回退到 F: 上的源目录。
cd /mnt/f/OpenASH2605
SRC="/mnt/f/夸克/dmuon-main/dmuon-main"
SP=$(wsl_venv/bin/python -c "import site; print(site.getsitepackages()[0])")
DST=/root/dmuon_pkg
TREE=$(cd "$SRC" && find dmuon -name '*.py' -o -name '*.cu' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)
echo "venv site-packages: $SP"
echo "source: $SRC | version: $(grep -m1 '^version' "$SRC/pyproject.toml" | cut -d'"' -f2) | package tree sha256: $TREE"
rm -rf "$DST/dmuon" "$SP/dmuon"
mkdir -p "$DST"
cp -r "$SRC/dmuon" "$DST/dmuon"
find "$DST/dmuon" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null
echo "$DST" > "$SP/dmuon_ext4.pth"
echo "$TREE" > "$DST/PACKAGE_TREE_SHA256.txt"
echo "installed: $(find "$DST/dmuon" -name '*.py' | wc -l) .py files -> $DST/dmuon (via $SP/dmuon_ext4.pth)"
wsl_venv/bin/python - <<'EOF' 2>&1 | grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /"
import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
t0 = time.time()
import torch
import dmuon
print('import dmuon (1st, cold pyc): %.1fs | version %s | backend: %s' % (time.time() - t0, dmuon.__version__, dmuon.get_ns_backend()))
assert dmuon.__file__.startswith('/root/dmuon_pkg/'), dmuon.__file__
EOF
wsl_venv/bin/python - <<'EOF' 2>&1 | grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /"
import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
t0 = time.time()
import torch
import dmuon
print('import dmuon (2nd, warm pyc): %.1fs' % (time.time() - t0))
EOF
