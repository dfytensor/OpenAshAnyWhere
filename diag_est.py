# -*- coding: utf-8 -*-
"""diag_est.py — EST 头的机制读数（只读；GPU 空闲时约 4 分钟；读法规则先于训练结果写在 dy e 的预注册里）。
对象：训练好的 v53dye@80k。复刻 bench 的召回探针（同采样器与种子 99，五个 gap），在重复段 A2 的目标位置上（k = 1..23）量：
  A. EST 头的读数（截获每层 est_table.slot_table 的调用）：
       查得率 = 读出非零（槽里有条目）的比例；读对率 = 读出等于 A1 里对应位置后继 token 的身份码的比例（逐层，以及「至少一层读对」）。
  B. 模型层面的消融（召回 gain = 新片段 CE − 重复段 CE，与官方 bench 同口径）：
       原样；EST 头关掉（所有层的 est_W 置零）；EST 读出换成理想值（重复段位置上的读出换成 A1 里对应位置后继的身份码）。
读法（预注册里写死）：若 EST 读对率高、关掉后召回明显下降 → EST 头是召回的新来源；
      若读对率高但关掉后几乎不变 → 下游没有学会用它（下一步是把读出直接接到词表上的指针式读出）；
      若读对率低 → 二元组地址的歧义或哈希碰撞是限制（下一步是三元组地址或更多槽位）。输出 diag_est.out。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from diag_dy_recall import KS, build_batches, P, lines   # noqa: E402
from train_ab import build                                         # noqa: E402
from fastdata import load_stream                                   # noqa: E402
import est_table                                                   # noqa: E402

CK = sys.argv[1] if len(sys.argv) > 1 else 'full_v53dye_80k'
SMOKE = len(sys.argv) > 2 and sys.argv[2] == '--smoke'            # 缩小的冒烟（GPU 上 2 条序列、1 个 gap、随机初始化：只验证脚本能跑通；数没有意义）
DEV = 'cuda'                                                     # 模型的前向依赖 Triton 核，没有 GPU 跑不了
GAPS = [32] if SMOKE else [32, 64, 128, 256, 384]
torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.to(DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
A_SPAN, PREFIX, NL = 24, 64, 5
orig = est_table.slot_table
CTX = {'mode': 'as-is', 't_idx': None, 'e_idx': None, 'cap': None}


def batches_for(gap):
    return build_batches(stream, gap, NBATCH=1, BS=2) if SMOKE else build_batches(stream, gap)


def spy(ids, value, E0, p1, p2, A):
    r, E1, pr = orig(ids, value, E0, p1, p2, A)
    if CTX['mode'] == 'ideal':
        r = r.clone()
        for i, t in enumerate(CTX['t_idx']):
            r[:, t] = value[:, CTX['e_idx'][i]]
    if CTX['cap'] is not None:
        CTX['cap'].append((value.detach().float().clone(), r.detach().float().clone()))
    return r, E1, pr


@torch.no_grad()
def run(m, ids, t_idx, e_idx, mode, cap=False):
    CTX.update({'mode': mode, 't_idx': t_idx, 'e_idx': e_idx, 'cap': [] if cap else None})
    est_table.slot_table = spy
    try:
        with AC:
            logits, _ = m(ids)
    finally:
        est_table.slot_table = orig
    return logits.float(), CTX['cap']


torch.manual_seed(2024)
m = build('v53dye').to(DEV)
if not SMOKE:
    m.load_state_dict(torch.load('/mnt/e/OpenASH_loom/%s/model.pt' % CK, map_location='cpu', weights_only=True), strict=True)
else:
    for a_ in m.decoder_layers:
        a_.self_attention_linear.est_W.data.normal_(0.0, 0.02)
m.eval()
ats = [l_.self_attention_linear for l_ in m.decoder_layers]
P('EST 头的机制读数：%s%s | est_W 的范数（逐层）%s' % (
    CK, '（GPU 缩小冒烟：随机初始化，数没有意义）' if SMOKE else '', ['%.3f' % a.est_W.float().norm().item() for a in ats]))
summary = {}
for gap in GAPS:
    p0 = PREFIX + A_SPAN + gap
    t_idx = [p0 + k - 1 for k in KS]
    e_idx = [PREFIX + k for k in KS]
    y_idx = [p0 + k for k in KS]
    batches = batches_for(gap)
    n = len(batches) * batches[0][0].shape[0] * len(KS)
    ce_f = 0.0
    for _, fre in batches:
        lg, _ = run(m, fre.to(DEV), t_idx, e_idx, 'as-is')
        ce_f += -torch.log_softmax(lg[:, t_idx], -1).gather(-1, fre[:, y_idx].to(DEV)[..., None]).squeeze(-1).sum().item()
    ce_f /= n
    P()
    P('=== gap %d | 新片段 CE %.3f ===' % (gap, ce_f))
    P('   条件               | top-1 %  | CE 重复  | gain     | 逐 k 的 top-1 %')
    row = {}
    for name, mode in (('原样', 'as-is'), ('EST 头关掉', 'as-is'), ('EST 读出换理想值', 'ideal')):
        if name == 'EST 头关掉':
            saved = [a.est_W.detach().clone() for a in ats]
            with torch.no_grad():
                for a in ats:
                    a.est_W.zero_()
        cap = name == '原样'
        t1 = torch.zeros(len(KS))
        ce = 0.0
        hit = torch.zeros(NL, len(KS))
        good = torch.zeros(NL, len(KS))
        any_hit = torch.zeros(len(KS))
        any_good = torch.zeros(len(KS))
        for rep, _ in batches:
            rep = rep.to(DEV)
            lg, caps = run(m, rep, t_idx, e_idx, mode, cap)
            lg_t = lg[:, t_idx]
            y = rep[:, y_idx]
            c = -torch.log_softmax(lg_t, -1).gather(-1, y[..., None]).squeeze(-1)
            ce += c.sum().item()
            t1 += (lg_t.argmax(-1) == y).float().sum(0).cpu()
            if cap:
                ah = torch.zeros(rep.shape[0], len(KS), dtype=torch.bool)
                ag = torch.zeros_like(ah)
                for l_, (val, r) in enumerate(caps):
                    for i, k in enumerate(KS):
                        rr = r[:, p0 + k - 1]
                        h = (rr.norm(dim=-1) > 0).cpu()
                        g = (torch.norm(rr - val[:, PREFIX + k], dim=-1) < 1e-5).cpu()
                        hit[l_, i] += h.float().sum()
                        good[l_, i] += g.float().sum()
                        ah[:, i] |= h
                        ag[:, i] |= g
                any_hit += ah.float().sum(0)
                any_good += ag.float().sum(0)
        ce /= n
        P('   %-18s | %7.1f  | %7.3f  | %+7.3f  | %s' % (
            name, t1.sum() / n * 100, ce, ce_f - ce, ' '.join('%3.0f' % (x / (n / len(KS)) * 100) for x in t1)))
        row[name] = (t1.sum() / n * 100, ce, ce_f - ce)
        if cap:
            nb = n / len(KS)
            P('      EST 查得率（读出非零，%%）逐层：%s | 至少一层查得 %.1f' % (
                ' / '.join('%.1f' % x for x in (hit.sum(1) / (nb * len(KS)) * 100).tolist()), any_hit.sum().item() / (nb * len(KS)) * 100))
            P('      EST 读对率（= A1 里对应位置后继的身份码，%%）逐层：%s | 至少一层读对 %.1f' % (
                ' / '.join('%.1f' % x for x in (good.sum(1) / (nb * len(KS)) * 100).tolist()), any_good.sum().item() / (nb * len(KS)) * 100))
            P('      读对率逐 k（第 4 层）：%s' % ' '.join('%3.0f' % (x / nb * 100) for x in good[4].tolist()))
        if name == 'EST 头关掉':
            for a, s_ in zip(ats, saved):
                a.est_W.data.copy_(s_)
    summary[gap] = row
P()
P('=== 汇总：召回 gain（新片段 − 重复）===')
P('   gap  |  原样   | EST 关掉 | 关掉造成的下降 | EST 理想值 | 理想值 − 原样')
for gap in GAPS:
    r = summary[gap]
    P('   %4d | %+6.3f | %+6.3f  | %+6.3f        | %+6.3f   | %+6.3f' % (
        gap, r['原样'][2], r['EST 头关掉'][2], r['原样'][2] - r['EST 头关掉'][2], r['EST 读出换理想值'][2], r['EST 读出换理想值'][2] - r['原样'][2]))
P()
P('DIAG EST DONE')
open('diag_est_smoke.out' if SMOKE else 'diag_est.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
