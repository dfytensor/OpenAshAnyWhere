# -*- coding: utf-8 -*-
"""verdict_dn.py — MEM 永久头消融 dn@80k 的预注册判据执行器

判据先于结果成文（REPORT_v35.md「📐 预注册：MEM 永久头消融 dn@80k」，2026-11-28 发射前），本脚本只做机械判定，
阈值全部取当时写下的字面值。判据之外的输出一律标注"事后诊断"，不得用于改写判据结论。
"""
import json
import math
import os
import sys

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DN, DMS, GDN = 'full_v53dn_80k', 'full_v53dms_80k', 'full_gdn_160k'
ARCHIVED_DMS = {384: 8.10, 1024: 7.55, 2048: 7.45}      # 归档值（报告中的两位小数）
GATE_40K = 9.61                                        # 判据 5：第 40000 步验证 ppl > 9.61 即停
RES = os.environ.get('DN_RESULTS', 'v35_release/results/longrange_results_dn80k.json')   # 环境变量仅供空跑测试用
if not os.path.exists(RES):
    RES = 'longrange_results.json'
R = json.load(open(RES, encoding='utf-8'))
missing = [k for k in (DN, DMS, GDN) if k not in R['A_len_ppl']]
assert not missing, ('results file %s lacks keys %s (has %s) - refuse to pass a verdict on a partial bench'
                     % (RES, missing, list(R['A_len_ppl'])))
ppl = {k: {int(L): p for L, ce, p in R['A_len_ppl'][k]} for k in (DN, DMS, GDN)}
RB = R['B_recall']
LENGTHS = sorted(ppl[DMS])
print('结果文件: %s' % RES)

print()
print('=== A. 长度扩展 ppl（同 span 同种子，三方同进程；差值为负 = dn 更好）===')
print('%6s %10s %10s %10s | %12s %12s' % ('L', 'dn@80k', 'dms@80k', 'GDN@160k', 'dn vs dms', 'dn vs GDN'))
for L in LENGTHS:
    a, b, c = ppl[DN][L], ppl[DMS][L], ppl[GDN][L]
    print('%6d %10.2f %10.2f %10.2f | %+11.2f%% %+11.2f%%' % (L, a, b, c, (a - b) / b * 100, (a - c) / c * 100))

print()
print('=== bench 复现性：本次重测的 dms@80k 对归档值（fastdata 接入后必须不变）===')
old, old_src = None, None
cands = []
for cand in ['v35_release/longrange_results.json'] + [
        os.path.join('v35_release/results', f) for f in os.listdir('v35_release/results')
        if f.endswith('.json') and 'dn80k' not in f and 'SYNTHETIC' not in f]:
    try:
        r = json.load(open(cand, encoding='utf-8'))
        if DMS in r.get('A_len_ppl', {}) and GDN in r.get('A_len_ppl', {}):
            cands.append((os.path.getmtime(cand), cand, r))
    except Exception:
        pass
if cands:                                   # 取最近修改的一份归档
    _, old_src, r = max(cands)
    old = {int(L): p for L, ce, p in r['A_len_ppl'][DMS]}
repro_ok = True
if old:
    for L in ARCHIVED_DMS:
        d = ppl[DMS][L] - old[L]
        repro_ok &= abs(d) <= 1e-3
        print('  @%d 重测 %.4f 对归档 %.4f（%s）：Δ %+.4f %s' % (L, ppl[DMS][L], old[L], old_src, d,
                                                           'OK' if abs(d) <= 1e-3 else '!! 偏离'))
else:
    for L, v in ARCHIVED_DMS.items():
        d = ppl[DMS][L] - v
        repro_ok &= abs(d) <= 0.01
        print('  @%d 重测 %.4f 对报告值 %.2f：Δ %+.4f %s' % (L, ppl[DMS][L], v, d, 'OK' if abs(d) <= 0.01 else '!! 偏离'))
print('  → %s' % ('bench 与归档一致' if repro_ok else '!! bench 数值与归档不一致——先查加载路径，再谈结论'))

print()
print('=== B. 远程复制召回 gain = fresh CE − repeat CE（越高越好）===')
print('%6s %10s %10s %10s | %10s %10s' % ('gap', 'dn@80k', 'dms@80k', 'GDN@160k', 'dn−dms', 'dn−GDN'))
for g in sorted(int(x) for x in RB):
    a, b, c = RB[str(g)][DN][2], RB[str(g)][DMS][2], RB[str(g)][GDN][2]
    print('%6d %10.2f %10.2f %10.2f | %+10.2f %+10.2f' % (g, a, b, c, a - b, a - c))

print()
print('=== 预注册判据（逐条机械判定）===')
# 1 主判据
imp2048 = (ppl[DMS][2048] - ppl[DN][2048]) / ppl[DMS][2048] * 100
w2048 = ppl[DN][2048] > ppl[DMS][2048]
w1024 = ppl[DN][1024] > ppl[DMS][1024]
if imp2048 >= 1.5 and not w1024:
    v1 = '成立 → MEM 头是长程负担（@2048 改善 %.2f%% ≥ 1.5%%，且 @1024 不劣化）' % imp2048
elif w2048 and w1024:
    v1 = '证伪 → MEM 头不是长程负担（@2048 与 @1024 均劣化）'
else:
    v1 = ('混合 → 两个预设结局都不满足（@2048 %+.2f%%，@1024 %s）；如实记录，不事后解释'
          % (imp2048, '劣化' if w1024 else '不劣化'))
print('1. 主判据（假说轴：长上下文）：%s' % v1)
# 2 LM 守门
deg384 = (ppl[DN][384] - ppl[DMS][384]) / ppl[DMS][384] * 100
print('2. LM 守门：@384 相对 dms@80k %+.2f%% → %s（阈值：劣化 ≤ 2%%）' % (
    deg384, 'PASS' if deg384 <= 2.0 else 'FAIL'))
# 3 对 GDN
n_not_worse = sum(1 for L in LENGTHS if ppl[DN][L] <= ppl[GDN][L])
lit = ppl[DN][384] < 8.10
same = ppl[DN][384] < ppl[GDN][384]
print('3. 对 GDN@160k：@384 = %.2f → 字面判据（< 8.10）%s；同场重测（< %.2f）%s%s' % (
    ppl[DN][384], 'HIT 头条反超' if lit else '未反超', ppl[GDN][384], 'HIT' if same else '未反超',
    '' if lit == same else '   ← 两者不一致，交用户裁定'))
print('   长度不劣（dn ≤ GDN）：%d/%d → %s（阈值 ≥ 5/7）' % (
    n_not_worse, len(LENGTHS), 'PASS' if n_not_worse >= 5 else 'FAIL'))
# 4 召回标价
d256 = RB['256'][DN][2] - RB['256'][DMS][2]
d384 = RB['384'][DN][2] - RB['384'][DMS][2]
pillars = [g for g, d in ((256, d256), (384, d384)) if d < -0.15]
print('4. 召回标价：gap 256 / 384 的 gain 相对 dms@80k %+.2f / %+.2f → %s' % (
    d256, d384, ('标注"MEM 头是长距召回支柱"（gap %s 劣化 > 0.15）' % pillars) if pillars else '未触发"召回支柱"标注'))
# 5 40k 守门
LOG = '/mnt/e/OpenASH_loom/full_v53dn_80k/train_log.json'
if os.path.exists(LOG):
    row = [r for r in json.load(open(LOG, encoding='utf-8'))['log'] if r.get('step') == 40000]
    if row:
        p40 = math.exp(row[0]['val_loss'])
        print('5. 40k 守门（只杀不捧）：第 40000 步验证 ppl %.2f → %s（阈值 > %.2f 即停；dms@80k 同步数 9.33）' % (
            p40, '未触发，训练跑满' if p40 <= GATE_40K else '触发', GATE_40K))
    else:
        print('5. 40k 守门：训练日志里没有 step 40000 的验证值')
else:
    print('5. 40k 守门：训练日志不存在（%s）' % LOG)
# 6 解码一致性 + O(1)
DEC = 'test_dn_decode.out'
if os.path.exists(DEC):
    print('6. 解码一致性 + O(1)（test_dn_decode.out 摘录；判读口径沿用 dml/dmq：argmax 一致 ~100%%，延迟/状态/显存随上下文不增长）')
    for ln in open(DEC, encoding='utf-8', errors='replace'):
        if '窗口@' in ln or '@ctx=' in ln:
            print('   ' + ln.rstrip())
else:
    print('6. 解码一致性：未找到 %s' % DEC)

print()
print('=== 事后诊断（不属于判据，不得用于改写上面的结论）===')
try:
    if 'D_gamma' in R:
        for k, tag in ((DN, 'dn@80k'), (DMS, 'dms@80k')):
            print('[%s] gen_model 流逐层平均半衰期 tok: %s' % (
                tag, ' '.join('%s' % (('%.0f' % h) if h == h and abs(h) < 1e6 else 'inf') for gm, h in R['D_gamma'][k])))
    import torch
    import torch.nn.functional as F
    from ckpt_guard import assert_zip_integrity
    for tag, path in (('dn@80k', '/mnt/e/OpenASH_loom/full_v53dn_80k/model.pt'),
                      ('dms@80k', '/mnt/f/OpenASH2605/full_v53dms_80k/model.pt')):
        assert_zip_integrity(path, tag)
        sd = torch.load(path, map_location='cpu', weights_only=True)
        layers = sorted({int(k.split('.')[1]) for k in sd if k.endswith('self_attention_linear.kv_loga')})
        print('[%s] kv 主记忆逐层逐头半衰期 tok（γ = exp(−softplus(kv_loga))；dms 的前 3 头由 state_split 强制为永久）' % tag)
        for i in layers:
            pre = 'decoder_layers.%d.self_attention_linear.' % i
            gam = torch.exp(-F.softplus(sd[pre + 'kv_loga'].float()))
            hl = [math.log(0.5) / math.log(min(float(x), 1 - 1e-12)) if float(x) < 1 else float('inf') for x in gam]
            beta = sd.get(pre + 'kv_beta')
            bs = '' if beta is None else ' | β ' + ' '.join('%.2f' % float(x) for x in beta.flatten())
            print('  L%-2d %s%s' % (i, ' '.join('%9.4g' % h for h in hl), bs))
except Exception as e:
    print('（事后诊断失败：%s）' % repr(e)[:200])

print()
print('VERDICT: %s | LM 守门 %s | 对 GDN 长度不劣 %d/%d | bench 复现性 %s' % (
    v1.split('（')[0], 'PASS' if deg384 <= 2.0 else 'FAIL', n_not_worse, len(LENGTHS),
    'OK' if repro_ok else 'MISMATCH'))
