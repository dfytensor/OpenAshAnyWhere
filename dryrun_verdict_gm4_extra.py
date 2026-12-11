# -*- coding: utf-8 -*-
"""dryrun_verdict_gm4_extra.py — verdict_gm4_extra.py 的干跑（CPU，约 2 秒）：用归档的 GM-3R 那一场的 bench 结果造五份假数据，逐一走通判读流程，
   核对结局映射的字样与退出码。只验证脚本不崩、阈值与映射按预注册执行；假数据本身没有含义。
   场景：① 召回领先且比 GM-3 好  ② 领先但与 GM-3 持平  ③ 领先丢失（同时比 GM-3 差）  ④ 均值过线但只有 3/5 个 gap 领先
         ⑤ 无结果（退出码 1）  ⑥ 被 40k 守门终止（退出码 1）
   如实：预注册的结局映射里「成立但更差」一格按它自己的常数是空的——比 GM-3 两种子均值（0.117）差 0.03 以上就意味着均值 ≤ 0.087，
   必然低于 +0.10 的判据线，只会落到「未通过：召回领先丢失」（场景 ③）。映射不回改，这里把它摆明。
输出 dryrun_verdict_gm4_extra.out。"""
import copy
import json
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/f/OpenASH2605/_dryrun_gm4_extra/'
shutil.rmtree(T, ignore_errors=True)
os.makedirs(T)
C, K, GM3, GM3R = 'full_gdnm4_160k', 'full_gdn_bs32_160k', 'full_gdnm3_160k', 'full_gdnm3_s2_160k'
R0 = json.load(open('v35_release/results/longrange_results_gm3s.json', encoding='utf-8'))
P0 = json.load(open('v35_release/results/pos2048_gm3s.json', encoding='utf-8'))
GAPS = sorted(R0['B_recall'], key=int)
d3 = [R0['B_recall'][g][GM3][2] - R0['B_recall'][g][K][2] for g in GAPS]          # GM-3（种子 2024）的五个差
m3 = sum(d3) / len(d3)
lines, ok = [], True


def run(tag, diffs=None, no_result=False, killed=False, show=False):
    global ok
    root, res, pos = T + tag + '_root/', T + tag + '_bench.json', T + tag + '_pos.json'
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    env = dict(os.environ, FAIR_ROOT=root, FAIR_RESULTS=res, FAIR_POS2048=pos)
    if diffs is not None:                      # 造一份带 gm4 行的假结果（killed 场景带着结果与终止标记一起给：终止标记优先）
        R, P = copy.deepcopy(R0), copy.deepcopy(P0)
        R['A_len_ppl'][C] = list(R['A_len_ppl'][GM3])
        for g, d in zip(GAPS, diffs):
            R['B_recall'][g][C] = list(R['B_recall'][g][GM3][:2]) + [R['B_recall'][g][K][2] + d]
        P[C] = dict(P[GM3])
        json.dump(R, open(res, 'w', encoding='utf-8'))
        json.dump(P, open(pos, 'w', encoding='utf-8'))
        os.makedirs(root + C)
        json.dump({'arch': 'gdnm4', 'params': 0, 'log': [{'step': 160000, 'loss': 1.0, 'lr': 0.0, 'ms_per_step': 150.0}]},
                  open(root + C + '/train_log.json', 'w', encoding='utf-8'))
    if killed:
        os.makedirs(root + C, exist_ok=True)
        open(root + C + '/KILLED_40k', 'w').close()
    r = subprocess.run(['wsl_venv/bin/python', 'verdict_gm4_extra.py'], env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    open(T + tag + '.out', 'w', encoding='utf-8').write(out)
    v = [ln for ln in out.splitlines() if ln.startswith('VERDICT(GM-4): ')]
    v = v[0] if v else '(no verdict line)'
    lines.append('%-10s rc=%d | %s' % (tag, r.returncode, v))
    if show:
        lines.append('   --- full output of scenario "%s" ---' % tag)
        lines.extend('   ' + ln for ln in out.splitlines())
    if 'Traceback' in out:
        lines.append('   !! Traceback in scenario %s' % tag)
        ok = False
    return r.returncode, v


lines.append('假数据的底：GM-3（种子 2024）对 GDN 公平配方的五个差 %s，均值 %+.3f；GM-3R 那一场的两个参照行原样保留' % (
    ' '.join('%+.3f' % x for x in d3), m3))
rc, v = run('better', [x + 0.10 for x in d3], show=True)
ok &= rc == 0 and v.endswith('成立：0.35 优于 0.5（GM 线的候选换成 gm4）')
rc, v = run('par', [x - 0.01 for x in d3])
ok &= rc == 0 and v.endswith('成立但未改良：0.5 与 0.35 持平')
rc, v = run('worse', [x - 0.08 for x in d3])
ok &= rc == 0 and v.endswith('未通过：召回领先丢失')
rc, v = run('fewwins', [0.30, 0.25, 0.05, -0.01, -0.02])
ok &= rc == 0 and v.endswith('未通过：召回领先丢失')
rc, v = run('noresult', no_result=True)
ok &= rc == 1 and v.endswith('未通过（无结果）')
rc, v = run('killed', killed=True)
ok &= rc == 1 and v.endswith('未通过（被 40k 守门终止）')
lines.append('')
lines.append('DRYRUN VERDICT GM4 EXTRA %s' % ('OK' if ok else 'FAIL'))
shutil.rmtree(T, ignore_errors=True)
open('dryrun_verdict_gm4_extra.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
sys.exit(0 if ok else 1)
