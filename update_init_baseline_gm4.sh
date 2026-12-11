#!/bin/bash
# update_init_baseline_gm4.sh — 把新变体 gdnm4 收进初始化哈希基线：先存到临时文件（CPU，约 7 分钟），确认与现有基线只差新增的 gdnm4 一条、
#   而且 gdnm4 的哈希 == gdnm3 的（同一个种子下初始权重相同：构造开关 identity_share 只是一个浮点属性，不消耗随机数），再替换。
#   「存到临时文件再逐条比对」与 init_regression.py check 是同一件事（check 也是逐个变体重算哈希再比），所以这里不再多跑一遍 check。
#   基线里已经有 gdnm4 时什么都不做。结论行：BASELINE OK / BASELINE NOT UPDATED（prelaunch_gm4.sh 读这一行）。
cd /mnt/f/OpenASH2605 || exit 1
if wsl_venv/bin/python -c "import json,sys; sys.exit(0 if 'gdnm4' in json.load(open('init_baseline.json', encoding='utf-8')) else 1)"; then
  echo "BASELINE OK (gdnm4 already registered: $(wsl_venv/bin/python -c "import json; print(len(json.load(open('init_baseline.json', encoding='utf-8'))))") archs)"
  exit 0
fi
wsl_venv/bin/python -u init_regression.py save _init_baseline_new.json > _init_baseline_save.out 2>&1
rc=$?
echo "save rc=$rc"; tail -n 1 _init_baseline_save.out
wsl_venv/bin/python - <<'EOF'
import json
old = json.load(open('init_baseline.json', encoding='utf-8'))
new = json.load(open('_init_baseline_new.json', encoding='utf-8'))
fo = sorted(set(old) - set(new))
fn = sorted(set(new) - set(old))
ch = sorted(k for k in set(old) & set(new) if old[k] != new[k])
print('old %d entries, new %d entries | removed: %s | added: %s | changed: %s' % (len(old), len(new), fo, fn, ch))
a, b = new.get('gdnm4', {}), new.get('gdnm3', {})
same = bool(a.get('sha256')) and a.get('sha256') == b.get('sha256') and a.get('params') == b.get('params')
print('gdnm4 与 gdnm3 的初始化哈希相同（= 同初始权重）: %s (params %s / %s)' % (same, a.get('params', a.get('error')), b.get('params')))
raise SystemExit(0 if (not fo and not ch and fn == ['gdnm4'] and same) else 1)
EOF
ok=$?
if [ $rc -eq 0 ] && [ $ok -eq 0 ]; then
  cp _init_baseline_new.json init_baseline.json && echo "BASELINE OK (gdnm4 added)"
else
  echo "BASELINE NOT UPDATED"
fi
rm -f _init_baseline_new.json
exit $ok
