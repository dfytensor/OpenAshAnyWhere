# -*- coding: utf-8 -*-
"""diag_dy_oracle.py — 理想读出对照（只读；GPU 空闲时约 3 分钟；非预注册诊断，只为决定下一根杠杆）。
问题：diag_dy_recall 显示 MEM 头读到的值被后来的写入冲掉很多（用当初的存键原样读，与理想值的余弦也只有 0.3–0.7）。
     这是召回上不去的原因，还是下游本来就没在充分利用读出来的东西？
做法：复刻 bench 的召回探针（同采样器与种子 99），截获每层主记忆那次 FLA 调用。在重复段 A2 的目标位置上（k = 1..23，由位置 p0+k−1 预测），
      把 MEM 头（前 3 个头）的读出 o 换成 α × 理想值 + (1 − α) × 实际读出；理想值 = 当初匹配的那条表项的值（A1 里后继位置的键 × 1/√K）。
      α = 0 是原样，α = 1 是「检索完全准确」。看模型自己的 top-1 与 CE 怎么变。
      条件：原样；全部 5 层换；只换第 ℓ 层（ℓ = 0..4）；全部层换 α = 0.25 / 0.5 / 0.75（剂量—反应）。
读法（先于数据）：全部层换理想值后若 top-1 冲到 90% 以上、CE 掉到 0.5 以下 → 检索保真度是瓶颈，杠杆在「减少表项互相干扰」；
      若只小幅改善 → 下游没有在充分利用读出的东西，杠杆在读出 / 训练信号那一侧。输出 diag_dy_oracle.out。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from diag_dy_recall import MH, KS, build_batches, P, lines   # noqa: E402
from train_ab import build                                         # noqa: E402
from fastdata import load_stream                                   # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
NL, A_SPAN, PREFIX = 5, 24, 64
orig = O.chunk_gated_delta_rule
CTX = {'layers': None, 'alpha': 0.0, 't_idx': None, 'e_idx': None, 'n': 0}


def spy(q, k, v, g, beta, **kw):
    o, s = orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
    main = q.shape[2] == 8 and q.shape[1] > 1
    layer = CTX['n'] if main else None
    if main:
        CTX['n'] += 1
    if main and CTX['alpha'] > 0 and layer in CTX['layers']:
        o = o.clone()
        sc = q.shape[-1] ** -0.5
        for i, t in enumerate(CTX['t_idx']):
            o[:, t, :MH, :] = CTX['alpha'] * (v[:, CTX['e_idx'][i], :MH, :] * sc).to(o.dtype) + (1.0 - CTX['alpha']) * o[:, t, :MH, :]
    return o, s


@torch.no_grad()
def run(m, ids, t_idx, e_idx, layers, alpha):
    CTX.update({'n': 0, 'alpha': alpha, 'layers': layers, 't_idx': t_idx, 'e_idx': e_idx})
    O.chunk_gated_delta_rule = spy
    try:
        with AC:
            logits, _ = m(ids)
    finally:
        O.chunk_gated_delta_rule = orig
    return logits.float()


CKS = [('dy@80k（种子 2024）', 'v53dy', 'full_v53dy_80k'), ('dyR@80k（种子 2025）', 'v53dy', 'full_v53dy_s2_80k')]
for tag, arch, ck in CKS:
    torch.manual_seed(2024)
    m = build(arch).cuda()
    m.load_state_dict(torch.load('/mnt/e/OpenASH_loom/%s/model.pt' % ck, map_location='cpu', weights_only=True), strict=True)
    m.eval()
    for gap in (32, 128, 384):
        p0 = PREFIX + A_SPAN + gap
        t_idx = [p0 + k - 1 for k in KS]
        e_idx = [PREFIX + k for k in KS]
        y_idx = [p0 + k for k in KS]
        batches = build_batches(stream, gap)
        # 新片段的 CE（原样，不替换）：每个 gap 只量一次
        ce_f = 0.0
        for _, fre in batches:
            lg = run(m, fre.cuda(), t_idx, e_idx, [], 0.0)
            ce_f += -torch.log_softmax(lg[:, t_idx], -1).gather(-1, fre[:, y_idx].cuda()[..., None]).squeeze(-1).sum().item()
        ce_f /= len(batches) * 16 * len(KS)
        conds = [('原样', [], 0.0), ('全部层换理想值', list(range(NL)), 1.0)] + [('只换第 %d 层' % l_, [l_], 1.0) for l_ in range(NL)] \
            + [('全部层 α=%.2f' % a, list(range(NL)), a) for a in (0.25, 0.5, 0.75)]
        P()
        P('=== %s | gap %d | 新片段 CE %.3f（原样）===' % (tag, gap, ce_f))
        P('   条件                 | top-1 %  | top-5 %  | CE 重复  | gain（新片段 − 重复）| 逐 k 的 top-1 %')
        prof = {}
        for name, layers, alpha in conds:
            t1 = torch.zeros(len(KS))
            t5 = ce = 0.0
            for rep, _ in batches:
                rep = rep.cuda()
                lg = run(m, rep, t_idx, e_idx, layers, alpha)
                lg_t = lg[:, t_idx]
                y = rep[:, y_idx]
                lp = torch.log_softmax(lg_t, -1)
                c = -lp.gather(-1, y[..., None]).squeeze(-1)
                assert float(c.min()) >= 0, 'negative CE'
                ce += c.sum().item()
                t1 += (lg_t.argmax(-1) == y).float().sum(0).cpu()
                t5 += (lg_t.topk(5, -1).indices == y[..., None]).any(-1).float().sum().item()
                prof[name] = prof.get(name, 0) + (lg_t.argmax(-1) == y).float().sum(0).cpu()
            n = len(batches) * 16 * len(KS)
            P('   %-20s | %7.1f  | %7.1f  | %7.3f  | %+7.3f              | %s' % (
                name, t1.sum() / n * 100, t5 / n * 100, ce / n, ce_f - ce / n, ' '.join('%3.0f' % (x / (n / len(KS)) * 100) for x in t1)))
    del m
    torch.cuda.empty_cache()
P()
P('DIAG DY ORACLE DONE')
open('diag_dy_oracle.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
