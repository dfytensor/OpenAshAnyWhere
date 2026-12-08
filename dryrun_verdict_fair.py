# -*- coding: utf-8 -*-
"""dryrun_verdict_fair.py — verdict_fair.py 的干跑（CPU，约 5 秒）：用现成的 LEE-2 / NOPE-1 结果拼一份以假乱真的输入
   （两条臂的训练期日志、bench 结果、2048 探针），确认判读脚本的每一步都能跑通、表格与判据的格式正确。
   假数据只用来走流程，数字没有意义。输出 dryrun_verdict_fair.out。"""
import json
import math
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
E = '/mnt/e/OpenASH_loom/'
T = '/mnt/f/OpenASH2605/_dryrun_fair/'
C = os.environ.get('FAIR_CONTESTANT', 'v53dy')            # 干跑哪一条 OpenASH 一侧就建哪一条的假目录（默认 v53dy；GM-1 用 gdnm）
ND = 'full_%s_160k' % C
shutil.rmtree(T, ignore_errors=True)
os.makedirs(T + 'full_gdn_bs32_160k')
os.makedirs(T + ND)
# 训练期日志：GDN@160k（bs16，20 个验证点 → 取前 20 个作为 160k 步的轨迹）；dy 用自己的 80k 轨迹外推
jg = json.load(open('/mnt/f/OpenASH2605/full_gdn_160k/train_log.json', encoding='utf-8'))
jn = json.load(open(E + 'full_v53dy_80k/train_log.json', encoding='utf-8'))
vg = [(e['step'], e['val']) for e in jg['log'] if 'val' in e]
vn = [(e['step'], e['val_loss']) for e in jn['log'] if 'val_loss' in e]


def mk(key, pts, ms):
    log = []
    for i, (s, v) in enumerate(pts):
        log.append({'step': s, 'loss': 1.0, 'lr': 3e-4, 'ms_per_step': ms, 'val_loss': v,
                    'val_loss_L1024': v * 0.97 + 0.01 * (i % 3), 'val_loss_L2048': v * 0.98})
    json.dump({'arch': 'x', 'params': 0, 'log': log, 'eval_lengths': [1024, 2048]}, open(T + key + '/train_log.json', 'w', encoding='utf-8'))


mk('full_gdn_bs32_160k', vg, 124.0)
mk(ND, [(s, v * (0.995 + 0.004 * (i % 4))) for i, (s, v) in enumerate(vg)], 139.0)
R = json.load(open('v35_release/results/longrange_results_lean_dy.json', encoding='utf-8'))
R['A_len_ppl']['full_gdn_bs32_160k'] = R['A_len_ppl']['full_gdn_160k']
R['B_recall'] = {g: {**d, 'full_gdn_bs32_160k': d['full_gdn_160k']} for g, d in R['B_recall'].items()}
R['A_len_ppl'][ND] = R['A_len_ppl']['full_v53dy_80k']
R['B_recall'] = {g: {**d, ND: d['full_v53dy_80k']} for g, d in R['B_recall'].items()}
json.dump(R, open(T + 'bench.json', 'w', encoding='utf-8'))
P = json.load(open('v35_release/results/pos2048_lean_dy.json', encoding='utf-8'))
P['full_gdn_bs32_160k'] = P['full_gdn_160k']
P[ND] = P['full_v53dy_80k']
json.dump(P, open(T + 'pos.json', 'w', encoding='utf-8'))
env = dict(os.environ, FAIR_ROOT=T, FAIR_RESULTS=T + 'bench.json', FAIR_POS2048=T + 'pos.json', FAIR_CONTESTANT=C)
r = subprocess.run(['wsl_venv/bin/python', 'verdict_fair.py'], env=env, capture_output=True, text=True)
out = r.stdout + r.stderr
open('dryrun_verdict_fair.out', 'w', encoding='utf-8').write(out)
print(out[-1500:])
print('exit', r.returncode)
shutil.rmtree(T, ignore_errors=True)
print('DRYRUN VERDICT FAIR DONE')
