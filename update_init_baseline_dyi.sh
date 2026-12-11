#!/bin/bash
# update_init_baseline_dyi.sh — 把新变体 v53dyi 收进初始化哈希基线：先存到临时文件，确认与现有基线只差新增条目，再替换。
cd /mnt/f/OpenASH2605 || exit 1
wsl_venv/bin/python -u init_regression.py save _init_baseline_new.json > _init_baseline_save.out 2>&1
rc=$?
echo "save rc=$rc"; tail -n 2 _init_baseline_save.out
echo "--- entries only in the current baseline (must be none) ---"
wsl_venv/bin/python - <<'EOF'
import json
old = json.load(open('init_baseline.json', encoding='utf-8'))
new = json.load(open('_init_baseline_new.json', encoding='utf-8'))
fo = set(old) - set(new)
fn = set(new) - set(old)
ch = sorted(k for k in set(old) & set(new) if old[k] != new[k])
print('old %d entries, new %d entries | removed: %s | added: %s | changed: %s' % (len(old), len(new), sorted(fo), sorted(fn), ch))
raise SystemExit(0 if (not fo and not ch and sorted(fn) == ['v53dyi']) else 1)
EOF
ok=$?
if [ $rc -eq 0 ] && [ $ok -eq 0 ]; then
  cp _init_baseline_new.json init_baseline.json && rm -f _init_baseline_new.json && echo "baseline updated (v53dyi added)"
else
  echo "NOT updating the baseline"; rm -f _init_baseline_new.json
fi
wsl_venv/bin/python -u init_regression.py check init_baseline.json 2>&1 | tail -n 2
exit $ok
