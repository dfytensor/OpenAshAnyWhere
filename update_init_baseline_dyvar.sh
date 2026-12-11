#!/bin/bash
# update_init_baseline_dyvar.sh <arch> — 把新的 dy 系变体收进初始化哈希基线（通用）。先存到临时文件（CPU，约 7 分钟），确认与现有基线只差新增的
#   这一个 arch、其余 0 变化，再替换；同时打印新变体的哈希是否等于 v53dy 的（零新增参数的变体应当相同 = 同初始权重）。
#   「存到临时文件再逐条比对」与 init_regression.py check 是同一件事。基线里已经有这个 arch 时什么都不做。
#   结论行：BASELINE OK / BASELINE NOT UPDATED。
cd /mnt/f/OpenASH2605 || exit 1
A="$1"
[ -n "$A" ] || { echo "usage: update_init_baseline_dyvar.sh <arch>"; exit 2; }
if wsl_venv/bin/python -c "import json,sys; sys.exit(0 if '$A' in json.load(open('init_baseline.json', encoding='utf-8')) else 1)"; then
  echo "BASELINE OK ($A already registered)"
  exit 0
fi
wsl_venv/bin/python -u init_regression.py save _init_baseline_new.json > _init_baseline_save.out 2>&1
rc=$?
echo "save rc=$rc"; tail -n 1 _init_baseline_save.out
A="$A" wsl_venv/bin/python - <<'EOF'
import json
import os
A = os.environ['A']
old = json.load(open('init_baseline.json', encoding='utf-8'))
new = json.load(open('_init_baseline_new.json', encoding='utf-8'))
fo = sorted(set(old) - set(new))
fn = sorted(set(new) - set(old))
ch = sorted(k for k in set(old) & set(new) if old[k] != new[k])
print('old %d entries, new %d entries | removed: %s | added: %s | changed: %s' % (len(old), len(new), fo, fn, ch))
a, b = new.get(A, {}), new.get('v53dy', {})
same = bool(a.get('sha256')) and a.get('sha256') == b.get('sha256') and a.get('params') == b.get('params')
print('%s 的初始化哈希与 v53dy 相同（= 同初始权重、同参数量）: %s (params %s / %s)' % (A, same, a.get('params', a.get('error')), b.get('params')))
raise SystemExit(0 if (not fo and not ch and fn == [A]) else 1)
EOF
ok=$?
if [ $rc -eq 0 ] && [ $ok -eq 0 ]; then
  cp _init_baseline_new.json init_baseline.json && echo "BASELINE OK ($A added)"
else
  echo "BASELINE NOT UPDATED"
fi
rm -f _init_baseline_new.json
exit $ok
