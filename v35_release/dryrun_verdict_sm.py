# -*- coding: utf-8 -*-
"""dryrun_verdict_sm.py — verdict_sm.py 的干跑（CPU，约 3 秒）：用现成的 dy@80k 曲线与 LEAN-2 的 bench 结果拼一份假输入，
   把判读脚本在三种情形下各走一遍：① 对照臂跑了、dz 全面更好；② 对照臂跑了、dz 不如对照臂；③ 对照臂按预注册跳过。
   假数据只用来走流程，数字没有意义。输出 dryrun_verdict_sm.out。"""
import json
import math
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
E = '/mnt/e/OpenASH_loom/'
T = '/mnt/f/OpenASH2605/_dryrun_sm/'
DZ, ZC, DY = 'full_v53dz_80k', 'full_v53zc_80k', 'full_v53dy_80k'
shutil.rmtree(T, ignore_errors=True)
real = json.load(open(E + DY + '/train_log.json', encoding='utf-8'))
R0 = json.load(open('v35_release/results/longrange_results_lean_dy.json', encoding='utf-8'))


def mk(key, factor, tag):
    os.makedirs(T + tag + '/' + key, exist_ok=True)
    log = [dict(r) for r in real['log']]
    if 'val_loss' in log[0]:
        pass
    for r in log:
        if 'val_loss' in r:
            r['val_loss'] = float(r['val_loss']) + math.log(factor)
    json.dump({'arch': 'x', 'params': 0, 'log': log}, open(T + tag + '/' + key + '/train_log.json', 'w', encoding='utf-8'))


def bench(tag, fdz, fzc, with_zc=True):
    R = json.loads(json.dumps(R0))
    R['A_len_ppl']['full_gdn_bs32_160k'] = R['A_len_ppl']['full_gdn_160k']
    R['B_recall'] = {g: {**d, 'full_gdn_bs32_160k': d['full_gdn_160k']} for g, d in R['B_recall'].items()}
    src = R['A_len_ppl']['full_v53dy_80k']
    R['A_len_ppl'][DZ] = [(L, ce, ppl * fdz) for (L, ce, ppl) in src]
    R['A_len_ppl'][DY] = src
    R['B_recall'] = {g: {**d, DZ: (d['full_v53dy_80k'][0], d['full_v53dy_80k'][1], d['full_v53dy_80k'][2] * (1.05 if fdz < 1 else 0.8))}
                     for g, d in R['B_recall'].items()}
    if with_zc:
        R['A_len_ppl'][ZC] = [(L, ce, ppl * fzc) for (L, ce, ppl) in src]
        R['B_recall'] = {g: {**d, ZC: d['full_v53dy_80k']} for g, d in R['B_recall'].items()}
    json.dump(R, open(T + tag + '/bench.json', 'w', encoding='utf-8'))


out = []
for tag, (fdz, fzc, with_zc) in (('case1', (0.975, 1.03, True)), ('case2', (1.0, 0.99, True)), ('case3', (0.97, 1.0, False))):
    mk(DY, 1.0, tag)
    mk(DZ, fdz, tag)
    if with_zc:
        mk(ZC, fzc, tag)
    bench(tag, fdz, fzc, with_zc)
    env = dict(os.environ, SM_ROOT=T + tag, SM_RESULTS=T + tag + '/bench.json', SM_POS2048=T + tag + '/bench.json')
    r = subprocess.run(['wsl_venv/bin/python', 'verdict_sm.py'], env=env, capture_output=True, text=True)
    out.append('##### %s (dz×%.3f, zc×%.3f, 对照臂%s)\n%s%s' % (tag, fdz, fzc, '跑了' if with_zc else '跳过', r.stdout, r.stderr))
open('dryrun_verdict_sm.out', 'w', encoding='utf-8').write('\n'.join(out))
for line in out:
    print(line.splitlines()[0])
    print('\n'.join(l for l in line.splitlines() if l.startswith('判据') or l.startswith('VERDICT')))
shutil.rmtree(T, ignore_errors=True)
print('DRYRUN VERDICT SM DONE')
