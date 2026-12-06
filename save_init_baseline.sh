#!/bin/bash
# save_init_baseline.sh — 把当前全部变体的初始化哈希写成新的基线（只在「检查通过且只有 NEW 条目」之后用），然后再检查一遍。
cd /mnt/f/OpenASH2605
wsl_venv/bin/python -u init_regression.py check init_baseline.json > /tmp/init_before.out 2>&1
grep -E "CHANGED|MISSING|init regression:" /tmp/init_before.out
if grep -q -E "CHANGED|MISSING" /tmp/init_before.out; then echo "REFUSING to save: the check reports CHANGED or MISSING archs"; exit 4; fi
grep "NEW" /tmp/init_before.out
wsl_venv/bin/python -u init_regression.py save init_baseline.json
wsl_venv/bin/python -u init_regression.py check init_baseline.json
