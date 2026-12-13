# -*- coding: utf-8 -*-
"""diag_est3.py — dye3（full_v53dye3_80k：dy + 输出端 EST-PTR 直通词表指针）的机制读数。
复刻 bench 的召回探针（同采样器与种子 99，五个 gap），量：
  A. 指针偏置 Δ3 在重复段真命中 / 重复段误命中 / 新片段命中时的均值，及 streak3 分布。
  B. 消融：原样 | 只关 2-gram | 只关 3-gram | 全关 EST-PTR（暴露 dy 原有 3 个 MEM 头的残余贡献）。
输出 diag_est3.out（--smoke 时写 diag_est3_smoke.out）。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from diag_dy_recall import KS, build_batches, P, lines   # noqa: E402
from train_ab import build                                         # noqa: E402
from fastdata import load_stream                                   # noqa: E402
import est_table                                                   # noqa: E402

CK = sys.argv[1] if len(sys.argv) > 1 else 'full_v53dye3_80k'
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

torch.manual_seed(2024)
m = build('v53dye3').to(DEV)
if not SMOKE:
    m.load_state_dict(torch.load('/mnt/e/OpenASH_loom/%s/model.pt' % CK, map_location='cpu', weights_only=True), strict=True)
else:
    with torch.no_grad():
        m.est_ptr.fc2.weight.normal_(0.0, 0.1)
        m.est_ptr.fc2.bias.fill_(0.5)
m.eval()
ptr = m.est_ptr
P('dye3 EST-PTR 机制读数：%s%s | fc1 范数 %.3f | fc2 范数 %.3f | fc2 bias %s' % (
    CK, '（GPU 缩小冒烟）' if SMOKE else '',
    ptr.fc1.weight.float().norm().item(), ptr.fc2.weight.float().norm().item(),
    ['%.3f' % x for x in ptr.fc2.bias.float().tolist()]))


@torch.no_grad()
def inspect_deltas(ids, t_idx, y_idx):
    with AC:
        h, _ = m._hidden(ids)
        base = m.head_score(h)
    hit2, pid2, _ = est_table.slot_lookup_tagged(ids, None, ptr.est_slots, ngram=2, need_state=False)
    hit3, pid3, _ = est_table.slot_lookup_tagged(ids, None, ptr.est_slots, ngram=3, need_state=False)
    str2, _ = est_table.causal_match_streak(ids, hit2, pid2)
    str3, _ = est_table.causal_match_streak(ids, hit3, pid3)
    h2_f, h3_f = hit2.float(), hit3.float()
    agree = (hit2 & hit3 & (pid2 == pid3)).float()
    lg_d = base.float()
    z_max = lg_d.max(dim=-1).values
    p2_c, p3_c = pid2.clamp(min=0), pid3.clamp(min=0)
    gap2 = ((lg_d.gather(-1, p2_c.unsqueeze(-1)).squeeze(-1) - z_max).clamp(-15.0, 0.0) / 10.0) * h2_f
    gap3 = ((lg_d.gather(-1, p3_c.unsqueeze(-1)).squeeze(-1) - z_max).clamp(-15.0, 0.0) / 10.0) * h3_f
    feat = torch.cat([
        h.float(), h2_f.unsqueeze(-1), h3_f.unsqueeze(-1), agree.unsqueeze(-1),
        gap2.unsqueeze(-1), gap3.unsqueeze(-1), str2.unsqueeze(-1), str3.unsqueeze(-1),
    ], dim=-1)
    deltas = 12.0 * torch.tanh(ptr.fc2(torch.nn.functional.silu(ptr.fc1(feat))) / 12.0)
    return (deltas[:, t_idx, 0], deltas[:, t_idx, 1], hit2[:, t_idx], hit3[:, t_idx],
            pid2[:, t_idx] == ids[:, y_idx], pid3[:, t_idx] == ids[:, y_idx], str2[:, t_idx], str3[:, t_idx])


summary = {}
for gap in GAPS:
    p0 = PREFIX + A_SPAN + gap
    t_idx = [p0 + k - 1 for k in KS]
    y_idx = [p0 + k for k in KS]
    batches = build_batches(stream, gap, NBATCH=1, BS=2) if SMOKE else build_batches(stream, gap)
    n = len(batches) * batches[0][0].shape[0] * len(KS)
    ce_f = 0.0
    fd3_sum = fd3_n = fstr3_sum = 0.0
    for _, fre in batches:
        fre = fre.to(DEV)
        with torch.no_grad(), AC:
            lg = m(fre)[0].float()
        y = fre[:, y_idx]
        ce_f += (-torch.log_softmax(lg[:, t_idx], -1).gather(-1, y[..., None]).squeeze(-1)).sum().item()
        _, d3, _, h3, _, _, _, s3 = inspect_deltas(fre, t_idx, y_idx)
        fd3_sum += (d3 * h3).sum().item(); fd3_n += h3.sum().item()
        fstr3_sum += s3.sum().item()
    ce_f /= n
    rd3_r = rd3_rn = rd3_w = rd3_wn = rstr3_sum = 0.0
    for rep, _ in batches:
        rep = rep.to(DEV)
        _, d3, _, h3, _, ok3, _, s3 = inspect_deltas(rep, t_idx, y_idx)
        m3r, m3w = h3 & ok3, h3 & (~ok3)
        rd3_r += (d3 * m3r).sum().item(); rd3_rn += m3r.sum().item()
        rd3_w += (d3 * m3w).sum().item(); rd3_wn += m3w.sum().item()
        rstr3_sum += s3.sum().item()
    P()
    P('=== gap %d | 新片段 CE %.3f | Δ3 均值：重复真命中 %+.2f / 重复误命中 %+.2f / 新片段命中 %+.2f | streak3 重复 %.2f / 新片段 %.3f ===' % (
        gap, ce_f, rd3_r / max(1.0, rd3_rn), rd3_w / max(1.0, rd3_wn), fd3_sum / max(1.0, fd3_n), rstr3_sum / n, fstr3_sum / n))
    P('   条件               | top-1 %%  | CE 重复  | gain     | 逐 k 的 top-1 %%')
    row = {}
    for name, o2, o3 in (('原样', False, False), ('只关 2-gram', True, False), ('只关 3-gram', False, True), ('全关 EST-PTR', True, True)):
        ptr.off_2g, ptr.off_3g = o2, o3
        t1 = torch.zeros(len(KS))
        ce = 0.0
        for rep, _ in batches:
            rep = rep.to(DEV)
            with torch.no_grad(), AC:
                lg = m(rep)[0].float()
            lg_t = lg[:, t_idx]
            y = rep[:, y_idx]
            ce += (-torch.log_softmax(lg_t, -1).gather(-1, y[..., None]).squeeze(-1)).sum().item()
            t1 += (lg_t.argmax(-1) == y).float().sum(0).cpu()
        ce /= n
        P('   %-18s | %7.1f  | %7.3f  | %+7.3f  | %s' % (
            name, t1.sum() / n * 100, ce, ce_f - ce, ' '.join('%3.0f' % (x / (n / len(KS)) * 100) for x in t1)))
        row[name] = (t1.sum() / n * 100, ce, ce_f - ce)
    ptr.off_2g = ptr.off_3g = False
    summary[gap] = row
P()
P('=== 汇总：召回 gain（新片段 − 重复）===')
P('   gap  |  原样   | 关2g   | 关3g   | 全关PTR | PTR 总贡献')
for gap in GAPS:
    r = summary[gap]
    P('   %4d | %+6.3f | %+6.3f | %+6.3f | %+7.3f | %+9.3f' % (
        gap, r['原样'][2], r['只关 2-gram'][2], r['只关 3-gram'][2], r['全关 EST-PTR'][2],
        r['原样'][2] - r['全关 EST-PTR'][2]))
P()
P('DIAG EST3 DONE')
open('diag_est3_smoke.out' if SMOKE else 'diag_est3.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
