#!/bin/bash
# pre_accept_dmk_check.sh — 验收链发射前：配对所需的 GDN@320k 基线权重与 dmk@160k 旗舰权重 CRC；链结果 JSON 清单
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import sys, os, json
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity
for p in ('/mnt/e/OpenASH_loom/full_gdn_320k/model.pt', '/mnt/e/OpenASH_loom/full_v53dmk_160k/model.pt'):
    assert_zip_integrity(p, p.split('/')[-2])
    print('CRC OK', p)
for f in ('ceval_full_gdn_320k.json', 'ceval_sft_gdn320k.json', 'ceval_grpo_gdn320k.json', 'ceval_grpo_gdn320k_c.json'):
    p = '/mnt/f/OpenASH2605/' + f
    if os.path.exists(p):
        d = json.load(open(p, encoding='utf-8'))
        print('%-28s acc %.4f n %d' % (f, d['acc'], d['n']))
    else:
        print('MISSING', f)
EOF
