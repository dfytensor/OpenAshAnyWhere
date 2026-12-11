# -*- coding: utf-8 -*-
"""diag_dy_recall.py — dy 系召回的瓶颈定位（只读；GPU 空闲时约 6 分钟；非预注册诊断，只为决定下一根杠杆）。
背景：dyi 说明 MEM 键里身份段的占比不是召回的杠杆；dy 的召回来自 MEM 永久头的转移表（移位写入 + 查询绑定：上一位置的键 → 当前 token 的键）。
     bench 的重复段 CE 仍有 2.3–3.7（新片段 3.7–3.8），离精确抄写很远。差在哪一环？
做法：复刻 bench_longrange 的 B 段探针（同采样器与种子 99），截获每层主记忆那次 FLA 调用的 q / k / v / o（布局 (B, S, H, D)，MEM 头 = 前 3 个头；
      核里的键是移位后的，值是不移位的键），在重复段 A2 的目标位置上（k = 1..23：目标 A[k]，由位置 p0+k−1 预测，此时已看到 A2 的 k 个 token）量：
  A. 模型自己：逐位置 top-1、P(目标)、CE（重复段对新片段）。
  B. 寻址：查询 key(A2) 对应当初存进去的 key(A1) 的余弦（整条键 / 学习扩展段）——同一个 token 在两个上下文里键差多少。
  C. 读出：MEM 头读到的 o 的前 96 维（身份码方向）在全词表里点名了哪个 token，是否就是下一个 token；o 与理想值（A1 里后继位置的键）的余弦、o 的范数。
     三个头合起来：任一头点名正确 / 多数头点名正确。
  D. 反事实（只改读的一侧，状态不变；用 fp32 递推重算 MEM 头的读，并先核对它与 FLA 核的 o 一致）：
     (a) 实际查询；(b) 用当初存进去的那把键原样读 = 假如上下文完全对上；(c) 只按身份寻址：查询只留身份段；(d) 只按学习扩展段寻址。
     (b) − (a) = 键随上下文漂移造成多少损失；(b) 离理想值多远 = 后来的写入把这条表项冲掉了多少；(c) 对 (a) = 纯身份寻址更好还是更糟。
  对照：新片段上同样的点名准确率（自然文本里「上一个 token → 下一个 token」的可预测度）。
输出 diag_dy_recall.out。"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
MH, DH = 3, 96                       # MEM 头数（dy：前 3 个头）、键里身份段的宽度
KS = list(range(1, 24))              # k = 1..23
lines = []


def P(s=''):
    print(s, flush=True)
    lines.append(s)


def build_batches(stream, gap, A_SPAN=24, PREFIX=64, BS=16, NBATCH=6):
    """与 bench_longrange.recall_ce 完全相同的采样顺序（生成器每 gap 重置为 99）。"""
    gen = torch.Generator(device='cpu').manual_seed(99)
    seq_len = PREFIX + A_SPAN + gap + A_SPAN
    out = []
    for _ in range(NBATCH):
        starts = torch.randint(0, stream.shape[0] - seq_len - 1, (BS,), generator=gen)
        rep, fre = [], []
        for i in starts.tolist():
            pre = stream[i:i + PREFIX]
            A = stream[i + PREFIX:i + PREFIX + A_SPAN]
            gap_tok = stream[i + PREFIX + A_SPAN:i + PREFIX + A_SPAN + gap]
            j = torch.randint(0, stream.shape[0] - A_SPAN - 1, (1,), generator=gen).item()
            rep.append(torch.cat([pre, A, gap_tok, A]))
            fre.append(torch.cat([pre, A, gap_tok, stream[j:j + A_SPAN]]))
        out.append((torch.stack(rep), torch.stack(fre)))
    return out


def mem_reads(km, vm, qm, t_idx, e_idx):
    """MEM 头的读（g = 0、β = 1 的 delta 规则，fp32 递推）：S_t = S_{t−1} + (v_t − S_{t−1} k_t) k_tᵀ，o_t = S_t q_t。
    km / vm / qm: (B, S, H, D)，其中 km 是核里移位后的键。在 t_idx 的每个位置上用四种查询各读一次，返回 dict of (B, T, H, D)。
    (a) 实际查询；(b) 当初存进去的那把键（位置 e_idx[i] 写入的键）；(c) 只留身份段的查询；(d) 只留学习扩展段的查询。"""
    B, S, H, D = km.shape
    sc = D ** -0.5                         # FLA 对查询的默认缩放（chunk.py：scale = K ** −0.5）
    St = km.new_zeros(B, H, D, D)
    z = torch.zeros_like(qm)
    qc = F.normalize(torch.cat([qm[..., :DH], z[..., DH:]], -1), dim=-1)
    qd = F.normalize(torch.cat([z[..., :DH], qm[..., DH:]], -1), dim=-1)
    out = {a: [] for a in 'abcd'}
    tset = {t: i for i, t in enumerate(t_idx)}
    for t in range(max(max(t_idx), max(e_idx)) + 1):        # 读发生在写之后（重复段在间隔之后），要跑到最后一个读取位置
        k_t = km[:, t]
        u = vm[:, t] - torch.einsum('bhvk,bhk->bhv', St, k_t)
        St = St + torch.einsum('bhv,bhk->bhvk', u, k_t)
        if t in tset:
            i = tset[t]
            for a, q_ in (('a', qm[:, t]), ('b', km[:, e_idx[i]]), ('c', qc[:, t]), ('d', qd[:, t])):
                out[a].append(torch.einsum('bhvk,bhk->bhv', St, q_) * sc)
    return {a: torch.stack(v, 1) for a, v in out.items()}


def name(o96, Cn):
    """o96: (..., H, DH) 读到的身份段；Cn: (H, DH, V) 全词表的身份码（已归一化）。返回每个头点名的 token (...)。"""
    return torch.einsum('...hd,hdv->...hv', F.normalize(o96.float(), dim=-1), Cn).argmax(-1)


def cos(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=-1)


class Acc:
    def __init__(self):
        self.s, self.k, self.mx = {}, {}, {}

    def add(self, key, x):
        self.s[key] = self.s.get(key, 0.0) + x.float().sum().item()

    def addk(self, key, x):                      # x: (B, 23) → 逐 k 累加
        self.k[key] = self.k.get(key, 0) + x.float().sum(0).cpu()

    def max(self, key, x):
        self.mx[key] = max(self.mx.get(key, 0.0), float(x))


def analyse(m, Cns, tag, stream, gaps, A_SPAN=24, PREFIX=64):
    """Cns: 逐层的 (MH, DH, V) 词表身份码。"""
    import open_ash_v3 as O
    cap = []
    orig = O.chunk_gated_delta_rule

    def spy(q, k, v, g, beta, **kw):
        o, s = orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
        if q.shape[2] == 8 and q.shape[1] > 1:                     # 主记忆那次调用：(B, S, 8, D)
            cap.append(tuple(z.detach().float() for z in (q, k, v, o)))
        return o, s

    AC = torch.autocast('cuda', dtype=torch.bfloat16)
    NL = len(m.decoder_layers)

    @torch.no_grad()
    def fwd(ids):
        cap.clear()
        O.chunk_gated_delta_rule = spy
        try:
            with AC:
                logits, _ = m(ids)
        finally:
            O.chunk_gated_delta_rule = orig
        return logits.float(), list(cap)

    for gap in gaps:
        p0 = PREFIX + A_SPAN + gap
        t_idx = [p0 + k - 1 for k in KS]
        e_idx = [PREFIX + k for k in KS]
        y_idx = [p0 + k for k in KS]
        acc = Acc()
        for rep, fre in build_batches(stream, gap, A_SPAN, PREFIX):
            rep, fre = rep.cuda(), fre.cuda()
            lg, caps = fwd(rep)
            y = rep[:, y_idx]
            lp = torch.log_softmax(lg[:, t_idx], -1)
            ce = -lp.gather(-1, y[..., None]).squeeze(-1)
            assert float(ce.min()) >= 0, 'negative CE'
            acc.addk('ce_r', ce)
            acc.addk('t1', (lg[:, t_idx].argmax(-1) == y).float())
            acc.add('pt', ce.exp())                                                  # 标量累加（2026-12-12：此前逐 k 累加后打印出荒唐数，原因未查明，不引用那个数）
            acc.addk('t5', (lg[:, t_idx].topk(5, -1).indices == y[..., None]).any(-1).float())
            for l_, (q, k, v, o) in enumerate(caps):
                qm, km, vm, om = q[..., :MH, :], k[..., :MH, :], v[..., :MH, :], o[..., :MH, :]
                q_t, k_st, v_st, o_t = qm[:, t_idx], km[:, e_idx], vm[:, e_idx], om[:, t_idx]
                cq = cos(q_t, k_st)
                acc.add(('cos_qk', l_), cq.mean(-1))                                   # 对头取平均（2026-12-12 更正：此前是三个头的和）
                acc.add(('cos_qk_id', l_), cos(q_t[..., :DH], k_st[..., :DH]).mean(-1))
                acc.add(('cos_qk_le', l_), cos(q_t[..., DH:], k_st[..., DH:]).mean(-1))
                acc.add(('onorm', l_), (o_t.norm(dim=-1) * q.shape[-1] ** 0.5).mean(-1))   # × √K：精确命中时为 1（查询带 1/√K 的缩放）
                cov = cos(o_t, v_st)                                                   # (B, 23, H)
                acc.add(('cos_ov', l_), cov.mean(-1))
                acc.add(('exact', l_), (cov >= 0.9).any(-1).float())                   # 精确读：任一头 cos(o, 理想值) ≥ 0.9
                ok = (name(o_t[..., :DH], Cns[l_]) == y[..., None])                 # (B, 23, H)
                for h in range(MH):
                    acc.add(('named', l_, h), ok[..., h].float())
                acc.add(('any', l_), ok.any(-1).float())
                acc.addk(('any', l_), ok.any(-1).float())
                acc.add(('maj', l_), (ok.float().sum(-1) >= 2).float())
                rd = mem_reads(km, vm, qm, t_idx, e_idx)
                acc.max(('chk', l_), (rd['a'] - o_t).abs().max())
                for a in 'cd':
                    oka = (name(rd[a][..., :DH], Cns[l_]) == y[..., None])
                    acc.add(('cf' + a, l_), oka.any(-1).float())
                acc.add(('cos_b', l_), cos(rd['b'], v_st).mean(-1))
                acc.add(('exact_b', l_), (cos(rd['b'], v_st) >= 0.9).any(-1).float())
                acc.add(('bnorm', l_), (rd['b'].norm(dim=-1) * q.shape[-1] ** 0.5).mean(-1))
                okb = (name(rd['b'][..., :DH], Cns[l_]) == y[..., None])
                acc.add(('cfb', l_), okb.any(-1).float())
            # 对照：新片段（同位置、目标是新片段里的 token）
            lgf, capsf = fwd(fre)
            yf = fre[:, y_idx]
            acc.addk('ce_f', -torch.log_softmax(lgf[:, t_idx], -1).gather(-1, yf[..., None]).squeeze(-1))
            acc.addk('t1_f', (lgf[:, t_idx].argmax(-1) == yf).float())
            for l_, (q, k, v, o) in enumerate(capsf):
                okf = (name(o[:, t_idx][:, :, :MH, :DH], Cns[l_]) == yf[..., None])
                acc.add(('fresh_any', l_), okf.any(-1).float())
        nb = 6 * 16
        n = nb * len(KS)
        P()
        P('=== %s | gap %d | 重复段 k = 1..23（%d 条序列）===' % (tag, gap, nb))
        P('   模型：top-1 %.1f%% | top-5 %.1f%% | P(目标) %.1f%% | CE 重复 %.3f / 新片段 %.3f → gain %+.3f' % (
            acc.k['t1'].sum() / n * 100, acc.k['t5'].sum() / n * 100, acc.s.get('pt', 0.0) / n * 100,
            acc.k['ce_r'].sum() / n, acc.k['ce_f'].sum() / n, (acc.k['ce_f'] - acc.k['ce_r']).sum() / n))
        P('   逐 k 的 top-1 %%     ：' + ' '.join('%4.1f' % (x / nb * 100) for x in acc.k['t1']))
        P('   逐 k 的 CE（重复）  ：' + ' '.join('%4.2f' % (x / nb) for x in acc.k['ce_r']))
        best = max(range(NL), key=lambda l_: acc.s.get(('any', l_), 0))
        P('   逐 k 的「任一 MEM 头点名正确」%%（第 %d 层）：' % best + ' '.join('%4.1f' % (x / nb * 100) for x in acc.k[('any', best)]))
        P('   层 | 寻址 cos(q, 存键) 整键/身份/学习段 | cos(o, 理想值) | 精确读%（任一头）| 点名正确 % 头0/头1/头2 | 任一头 | 多数头 || 存键原样读：cos / 精确读% / 任一头点名% | 只按身份点名% | 只按学习段点名% | 新片段任一头点名%')
        for l_ in range(NL):
            g = lambda key: acc.s.get(key, 0.0) / n          # noqa: E731
            P('   %d  | %.3f / %.3f / %.3f | %.3f | %.1f | %.1f / %.1f / %.1f | %.1f | %.1f || %.3f / %.1f / %.1f | %.1f | %.1f | %.1f' % (
                l_, g(('cos_qk', l_)), g(('cos_qk_id', l_)), g(('cos_qk_le', l_)), g(('cos_ov', l_)), g(('exact', l_)) * 100,
                g(('named', l_, 0)) * 100, g(('named', l_, 1)) * 100, g(('named', l_, 2)) * 100,
                g(('any', l_)) * 100, g(('maj', l_)) * 100,
                g(('cos_b', l_)), g(('exact_b', l_)) * 100, g(('cfb', l_)) * 100, g(('cfc', l_)) * 100, g(('cfd', l_)) * 100,
                g(('fresh_any', l_)) * 100))
        P('   递推对 FLA 核的 o 的最大绝对差（逐层）：' + ' '.join('%.1e' % acc.mx.get(('chk', l_), float('nan')) for l_ in range(NL)))


def vocab_codes(m):
    """逐层的 (MH, DH, V) 全词表身份码（与 forward 里 c_tok 的算法逐行相同：state_em → state_proj → view(d_head, heads) → × em_scale），已归一化。"""
    a0 = m.decoder_layers[0].self_attention_linear
    V = a0.state_em.num_embeddings
    ids = torch.arange(V, device=next(m.parameters()).device).view(1, -1)
    out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for layer in m.decoder_layers:
            a = layer.self_attention_linear
            c_raw = a.state_em(ids)
            if a.state_proj is not None:
                c_raw = a.state_proj(c_raw)
            c = (c_raw.view(1, V, a.d_head, a.heads).permute(0, 2, 1, 3) * a.em_scale)[0]        # (d_head, V, H)
            out.append(F.normalize(c.permute(2, 0, 1)[:MH].float(), dim=1))
    return out


if __name__ == '__main__':
    import torch as _t
    from fastdata import load_stream                                   # noqa: E402
    from train_ab import build                                         # noqa: E402

    _t.manual_seed(2024)
    stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
    if stream.device.type != 'cpu':
        stream = stream.cpu()
    stream = stream.cuda()
    CKS = [('dy@80k（种子 2024）', 'v53dy', 'full_v53dy_80k'), ('dyR@80k（种子 2025）', 'v53dy', 'full_v53dy_s2_80k'),
           ('dyi@80k（身份段占一半能量）', 'v53dyi', 'full_v53dyi_80k')]
    for tag, arch, ck in CKS:
        _t.manual_seed(2024)
        m = build(arch).cuda()
        m.load_state_dict(_t.load('/mnt/e/OpenASH_loom/%s/model.pt' % ck, map_location='cpu', weights_only=True), strict=True)
        m.eval()
        with _t.no_grad():
            analyse(m, vocab_codes(m), tag, stream, [32, 128, 384])
        del m
        _t.cuda.empty_cache()
    P()
    P('DIAG DY RECALL DONE')
    open('diag_dy_recall.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
