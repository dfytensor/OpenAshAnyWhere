# -*- coding: utf-8 -*-
"""diag_est2.py — dye2（带精确标签校验的双头 EST：2-gram + 3-gram，各 16384 槽位）的机制读数（只读；GPU 空闲时约 4 分钟）。
复刻 bench 的召回探针（同采样器与种子 99，五个 gap），量：
  A. 两个 EST 头各自的查得率（hit）与读对率（pred_id == A1[k]），分别在重复段（REP）与新片段（FRESH，误报率）。
  B. 消融（召回 gain = 新片段 CE − 重复段 CE）：原样 | 关掉 2-gram | 关掉 3-gram | 全关 EST | 3-gram 换理想值。
输出 diag_est2.out（--smoke 时写 diag_est2_smoke.out）。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from diag_dy_recall import KS, build_batches, P, lines   # noqa: E402
from train_ab import build                                         # noqa: E402
from fastdata import load_stream                                   # noqa: E402
import est_table                                                   # noqa: E402

CK = sys.argv[1] if len(sys.argv) > 1 else 'full_v53dye2_80k'
SMOKE = len(sys.argv) > 2 and sys.argv[2] == '--smoke'
DEV = 'cuda'
GAPS = [32] if SMOKE else [32, 64, 128, 256, 384]
torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.to(DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
A_SPAN, PREFIX = 24, 64
orig = est_table.slot_lookup_tagged
CTX = {'ideal3': False, 't_idx': None, 'y_idx': None, 'cap': None}


def spy(ids, state, A, ngram=3, need_state=True):
    hit, pid, st = orig(ids, state, A, ngram=ngram, need_state=need_state)
    if CTX['cap'] is not None:
        CTX['cap'][ngram] = (hit.detach().clone(), pid.detach().clone())
    if CTX['ideal3'] and ngram == 3:
        hit, pid = hit.clone(), pid.clone()
        for t, y in zip(CTX['t_idx'], CTX['y_idx']):
            hit[:, t] = True
            pid[:, t] = ids[:, y]
    return hit, pid, st


@torch.no_grad()
def run(m, ids, t_idx, y_idx, ideal3=False, cap=False):
    CTX.update({'ideal3': ideal3, 't_idx': t_idx, 'y_idx': y_idx, 'cap': {} if cap else None})
    est_table.slot_lookup_tagged = spy
    try:
        with AC:
            logits, _ = m(ids)
    finally:
        est_table.slot_lookup_tagged = orig
    return logits.float(), CTX['cap']


torch.manual_seed(2024)
m = build('v53dye2').to(DEV)
if not SMOKE:
    m.load_state_dict(torch.load('/mnt/e/OpenASH_loom/%s/model.pt' % CK, map_location='cpu', weights_only=True), strict=True)
else:
    with torch.no_grad():
        for l_ in m.decoder_layers:
            for w in l_.self_attention_linear.est_Ws:
                w.normal_(0.0, 0.02)
m.eval()
ats = [l_.self_attention_linear for l_ in m.decoder_layers]
P('EST2 头的机制读数：%s%s' % (CK, '（GPU 缩小冒烟）' if SMOKE else ''))
P('   est_W2 (2-gram) 范数逐层：%s' % ['%.3f' % a.est_Ws[0].float().norm().item() for a in ats])
P('   est_W3 (3-gram) 范数逐层：%s' % ['%.3f' % a.est_Ws[1].float().norm().item() for a in ats])
summary = {}
for gap in GAPS:
    p0 = PREFIX + A_SPAN + gap
    t_idx = [p0 + k - 1 for k in KS]
    y_idx = [p0 + k for k in KS]
    batches = build_batches(stream, gap, NBATCH=1, BS=2) if SMOKE else build_batches(stream, gap)
    n = len(batches) * batches[0][0].shape[0] * len(KS)
    ce_f = 0.0
    f_hit = {2: 0.0, 3: 0.0}
    f_wrong = {2: 0.0, 3: 0.0}
    for _, fre in batches:
        fre = fre.to(DEV)
        lg, caps = run(m, fre, t_idx, y_idx, False, True)
        y = fre[:, y_idx]
        ce_f += -torch.log_softmax(lg[:, t_idx], -1).gather(-1, y[..., None]).squeeze(-1).sum().item()
        for ng in (2, 3):
            h, p = caps[ng]
            ht, pt = h[:, t_idx], p[:, t_idx]
            f_hit[ng] += ht.float().sum().item()
            f_wrong[ng] += (ht & (pt != y)).float().sum().item()
    ce_f /= n
    P()
    P('=== gap %d | 新片段 CE %.3f | 新片段误报率：2-gram %.1f%% (hit %.1f%%) / 3-gram %.1f%% (hit %.1f%%) ===' % (
        gap, ce_f, 100 * f_wrong[2] / n, 100 * f_hit[2] / n, 100 * f_wrong[3] / n, 100 * f_hit[3] / n))
    P('   条件               | top-1 %%  | CE 重复  | gain     | 逐 k 的 top-1 %%')
    row = {}
    saved = [[w.detach().clone() for w in a.est_Ws] for a in ats]
    for name, off_idx, ideal3 in (
        ('原样', (), False),
        ('只关 2-gram', (0,), False),
        ('只关 3-gram', (1,), False),
        ('全关 EST', (0, 1), False),
        ('3-gram 换理想值', (), True),
    ):
        with torch.no_grad():
            for a, sv in zip(ats, saved):
                for j in (0, 1):
                    a.est_Ws[j].copy_(sv[j])
                    if j in off_idx:
                        a.est_Ws[j].zero_()
        cap = name == '原样'
        t1 = torch.zeros(len(KS))
        ce = 0.0
        r_hit, r_right = {2: 0.0, 3: 0.0}, {2: 0.0, 3: 0.0}
        for rep, _ in batches:
            rep = rep.to(DEV)
            lg, caps = run(m, rep, t_idx, y_idx, ideal3, cap)
            lg_t = lg[:, t_idx]
            y = rep[:, y_idx]
            ce += (-torch.log_softmax(lg_t, -1).gather(-1, y[..., None]).squeeze(-1)).sum().item()
            t1 += (lg_t.argmax(-1) == y).float().sum(0).cpu()
            if cap:
                for ng in (2, 3):
                    h, p = caps[ng]
                    ht, pt = h[:, t_idx], p[:, t_idx]
                    r_hit[ng] += ht.float().sum().item()
                    r_right[ng] += (ht & (pt == y)).float().sum().item()
        ce /= n
        P('   %-18s | %7.1f  | %7.3f  | %+7.3f  | %s' % (
            name, t1.sum() / n * 100, ce, ce_f - ce, ' '.join('%3.0f' % (x / (n / len(KS)) * 100) for x in t1)))
        row[name] = (t1.sum() / n * 100, ce, ce_f - ce)
        if cap:
            for ng in (2, 3):
                P('      %d-gram 重复段：查得 %.1f%% | 读对 %.1f%%（命中精确率 %.1f%%）' % (
                    ng, 100 * r_hit[ng] / n, 100 * r_right[ng] / n, 100 * r_right[ng] / max(1.0, r_hit[ng])))
    with torch.no_grad():
        for a, sv in zip(ats, saved):
            for j in (0, 1):
                a.est_Ws[j].copy_(sv[j])
    summary[gap] = row
P()
P('=== 汇总：召回 gain（新片段 − 重复）===')
P('   gap  |  原样   | 关2g   | 关3g   | 全关EST | 关掉总下降 | 3g理想值 | 理想−原样')
for gap in GAPS:
    r = summary[gap]
    P('   %4d | %+6.3f | %+6.3f | %+6.3f | %+7.3f | %+9.3f | %+8.3f | %+8.3f' % (
        gap, r['原样'][2], r['只关 2-gram'][2], r['只关 3-gram'][2], r['全关 EST'][2],
        r['原样'][2] - r['全关 EST'][2], r['3-gram 换理想值'][2], r['3-gram 换理想值'][2] - r['原样'][2]))
P()
P('DIAG EST2 DONE')
open('diag_est2_smoke.out' if SMOKE else 'diag_est2.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
