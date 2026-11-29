# -*- coding: utf-8 -*-
"""verdict_dme_ns.py — dme_ns@40k 散布初始化去混淆的预注册判读执行器

判读口径先于结果成文（REPORT_v35.md「📐 预注册：dme_ns@40k 散布初始化去混淆」，2026-11-29 发射前），本脚本只做机械执行。
dme@40k 的 checkpoint 已损坏隔离，只能比对报告归档值（两位小数）；其余四个模型同场重测，作复现性守门。
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

NS, DMS, T1024, D80, G1 = ('full_v53dme_ns_40k', 'full_v53dms_40k', 'full_v53dme_40k_t1024',
                           'full_v53dme_80k', 'full_gdn_80k_fixed')
NAME = {NS: 'dme_ns@40k', DMS: 'dms@40k', T1024: 'dme_t1024', D80: 'dme@80k', G1: 'GDN-1ep'}
ARCH = {   # 报告归档值（两位小数），L = 64..2048
    DMS: [12.64, 10.91, 9.79, 9.37, 9.17, 8.82, 8.72],
    T1024: [13.42, 11.52, 10.24, 9.76, 9.54, 9.11, 9.01],
    D80: [11.41, 9.69, 8.60, 8.20, 8.02, 7.76, 7.93],
    G1: [12.07, 10.15, 8.89, 8.42, 8.19, 7.70, 7.53],
}
DME = [12.83, 11.05, 9.92, 9.50, 9.33, 9.09, 9.325]   # dme@40k 归档；@2048 两场为 9.32/9.33，按预注册取 9.325
LENGTHS = [64, 128, 256, 384, 512, 1024, 2048]
TOL = 0.015                                          # 复现性守门容差（预注册判读 3）

RES = os.environ.get('NS_RESULTS', 'v35_release/results/longrange_results_dme_ns40k.json')
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
missing = [k for k in (NS, DMS, T1024, D80, G1) if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks keys %s (has %s) - refuse to pass a verdict on a partial bench'
                     % (RES, missing, list(R['A_len_ppl'])))
ppl = {k: [x[2] for x in R['A_len_ppl'][k]] for k in (NS, DMS, T1024, D80, G1)}
print('结果文件: %s' % RES)

print()
print('=== A. 长度扩展 ppl（同 span 同种子；dme@40k 为归档值，其余为本场实测）===')
print('%6s %10s %12s %9s %10s %9s %9s | %s' % ('L', 'dme_ns@40k', 'dme@40k(归档)', 'dms@40k', 'dme_t1024', 'dme@80k', 'GDN-1ep', 'ns 对 dme 归档'))
for i, L in enumerate(LENGTHS):
    print('%6d %10.2f %12.2f %9.2f %10.2f %9.2f %9.2f | %+6.2f%%' % (
        L, ppl[NS][i], DME[i], ppl[DMS][i], ppl[T1024][i], ppl[D80][i], ppl[G1][i], (ppl[NS][i] / DME[i] - 1) * 100))

print()
print('=== 复现性守门（同场重测 对 报告归档；容差 %.3f）===' % TOL)
gate_ok = True
for k in (DMS, T1024, D80, G1):
    d = [ppl[k][i] - ARCH[k][i] for i in range(7)]
    worst = max(abs(x) for x in d)
    ok = worst <= TOL
    gate_ok &= ok
    print('  %-10s 最大偏差 %.4f（%s）%s' % (NAME[k], worst, ' '.join('%+.3f' % x for x in d), ' OK' if ok else ' !! 超差'))
print('  → %s' % ('四个模型均与归档一致' if gate_ok else '!! 复现性守门未过——先查加载路径，以下判读作废'))

print()
print('=== 预注册判读（机械执行）===')
d384 = (ppl[NS][3] / DME[3] - 1) * 100
if abs(d384) <= 1.0:
    v1 = '散布初始化在 40k 的效应可忽略（|Δ| ≤ 1%）→ 三条受影响结论按原数值恢复有效并加脚注'
elif d384 < 0:
    v1 = 'dme_ns 优 %.2f%%（> 1%%）→ 散布初始化在 40k 有害' % -d384
else:
    v1 = 'dme_ns 劣 %.2f%%（> 1%%）→ 散布初始化在 40k 有益；记为候选旋钮，本实验内不晋级、不改配方' % d384
print('1. 主量：dme_ns@40k @384 = %.2f 对 dme@40k 归档 %.2f → Δ %+.2f%%：%s' % (ppl[NS][3], DME[3], d384, v1))
w = [(L, (ppl[NS][i] / DME[i] - 1) * 100) for i, L in enumerate(LENGTHS)]
print('2. 七长度（ns 对归档）：%s（@2048 归档按 9.325 计）' % '  '.join('@%d %+.2f%%' % x for x in w))
print('3. 复现性守门：%s' % ('PASS' if gate_ok else 'FAIL'))

print()
print('=== 去混淆重算（两端同为统一初值；括号内为原先被初始化混入的数值，按归档值重算）===')


def rel(a, b, i):
    return (a[i] / b[i] - 1) * 100


for i, L in enumerate(LENGTHS):
    print('  @%-4d ① 门控@40k dms/ns %+.2f%%（原 dms/dme %+.2f%%）| ② 长窗代价 t1024/ns %+.2f%%（原 %+.2f%%）| ③ dme 40k→80k d80/ns %+.2f%%（原 %+.2f%%）' % (
        L, rel(ppl[DMS], ppl[NS], i), rel(ARCH[DMS], DME, i), rel(ppl[T1024], ppl[NS], i), rel(ARCH[T1024], DME, i),
        rel(ppl[D80], ppl[NS], i), rel(ARCH[D80], DME, i)))

print()
print('=== B. 远程复制召回（rep CE，越低越好；dme@40k 无可靠归档，仅列本场，参考不进判读）===')
RB = R['B_recall']
gaps = sorted(int(g) for g in RB)
print('%6s' % 'gap' + ''.join(NAME[k].rjust(12) for k in (NS, DMS, T1024, D80, G1)))
for g in gaps:
    print('%6d' % g + ''.join(('%.2f' % RB[str(g)][k][0]).rjust(12) for k in (NS, DMS, T1024, D80, G1)))

print()
print('=== 训练期验证 ppl（256 窗口，T=384；同协议逐步对齐）===')
try:
    ns_log = json.load(open('/mnt/e/OpenASH_loom/full_v53dme_ns_40k/train_log.json', encoding='utf-8'))['log']
    dme_log = json.load(open('/mnt/f/OpenASH2605/full_v53dme_40k_CORRUPT_o_read_L3/train_log.json', encoding='utf-8'))['log']
    a = {r['step']: math.exp(r['val_loss']) for r in ns_log if 'val_loss' in r}
    b = {r['step']: math.exp(r['val_loss']) for r in dme_log if 'val_loss' in r}
    print('%7s %10s %12s | %s' % ('step', 'dme_ns@40k', 'dme@40k(散布)', 'ns 对 dme'))
    for s in sorted(set(a) & set(b)):
        print('%7d %10.2f %12.2f | %+6.2f%%' % (s, a[s], b[s], (a[s] / b[s] - 1) * 100))
except Exception as e:
    print('（训练日志读取失败：%s）' % repr(e)[:160])

print()
print('VERDICT: %s | 复现性守门 %s' % (v1.split('（')[0].split('→')[0].strip(), 'PASS' if gate_ok else 'FAIL'))
