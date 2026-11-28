#!/bin/bash
# run_py.sh <script.py> — 在 WSL venv 里跑一个脚本；输出写入仓库目录下的 <同名>.out（WSL 的 /tmp 在调用之间会被清空，不要依赖）
cd /mnt/f/OpenASH2605
OUT="$(basename "$1" .py).out"
wsl_venv/bin/python -u "$1" > "$OUT" 2>&1
echo "exit=$? -> $OUT"
grep -v -i -E "warning|include|define|note:|__triton|POSIX|in file|from /|pyconfig|features.h" "$OUT" | tail -40
