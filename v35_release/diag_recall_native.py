# -*- coding: utf-8 -*-
"""diag_recall.py — 召回差距的机制诊断（免训练，用现成 checkpoint；GPU 空闲时运行）
问题：dms@160k 对 GDN@320k 的配对召回在 gap 32–256 落后 0.11–0.16（gain）。差距出在哪一步？
做法：复刻 bench_longrange 的 B 段探针（同 span 长度、同前缀、同采样器与种子），把重复段 A2 的 24 个位置逐个拆开：
  k=1 是 A2 的第一个 token（此时模型还没看到任何"这是重复"的线索），k 越大可用的重复线索越多。
  逐位置指标：CE（重复段 / 新鲜段）、top-1 命中、top-5 命中、P(正确 token)。
  "认出重复"的速度 = 这些指标随 k 收敛的快慢。
消融（仅 dms）：把侧记忆的路由门关掉（dm_route → −20，sigmoid≈0），看召回与 LM 变化 → 现有召回有多少来自侧记忆。
对照区：前缀 + A1（位置 0..87）的 CE = 两模型在这些窗口上对"普通文本"的 LM 水平。
"""
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r'F:\OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build
from baseline_fla import build_gdn, FlaLMWrapper
from ckpt_guard import assert_zip_integrity
sys.path.insert(0, r'F:\OpenASH2605')

DEV = 'cuda'
torch.manual_seed(2024)
DATA = r'F:\OpenASH2605\minimind_data\pretrain_cached_1270238_384.pt'
assert_zip_integrity(DATA, 'training data cache (source zip, native)')
stream = torch.cat([d.long() for d in torch.load(DATA, map_location='cpu', weights_only=True)]).cuda()
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CK_D = r'E:\OpenASH_loom\full_v53dms_160k\model.pt'
CK_G = r'E:\OpenASH_loom\full_gdn_320k\model.pt'
A_SPAN, PREFIX, BS, NBATCH = 24, 64, 16, 6
GAPS = [32, 128, 384]


def load_dms():
    assert_zip_integrity(CK_D, 'dms@160k')
    torch.manual_seed(2024)
    m = build('v53dms')
    ret = m.load_state_dict(torch.load(CK_D, map_location='cpu', weights_only=True), strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, ret
    return m.eval().cuda()


def load_gdn():
    assert_zip_integrity(CK_G, 'gdn@320k')
    torch.manual_seed(2024)
    m = FlaLMWrapper(build_gdn())
    ret = m.load_state_dict(torch.load(CK_G, map_location='cpu', weights_only=True), strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, ret
    return m.eval().cuda()


@torch.no_grad()
def stats(m, ids):
    """ids (B,S)；返回逐位置 (B,S-1) 的 CE / top1 / top5 / P(target)，目标 = ids[:,1:]"""
    with AC:
        logits, _ = m(ids)
    lg = logits[:, :-1].float()
    t = ids[:, 1:]
    lp = torch.log_softmax(lg, -1)
    ce = -lp.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    top1 = (lg.argmax(-1) == t).float()
    top5 = (lg.topk(5, -1).indices == t.unsqueeze(-1)).any(-1).float()
    p = lp.gather(-1, t.unsqueeze(-1)).squeeze(-1).exp()
    del lg, lp, logits
    return ce, top1, top5, p


def build_batches(gap):
    """与 bench_longrange.recall_ce 完全相同的采样顺序（生成器每 gap 重置为 99）"""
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


def run(m, tag, ablate_side=False):
    if ablate_side:
        for layer in m.decoder_layers:
            layer.self_attention_linear.dm_route.data.fill_(-20.0)
    print()
    print('=== %s ===' % tag, flush=True)
    res = {}
    for gap in GAPS:
        lo = PREFIX + A_SPAN + gap - 1            # A2 段在 targets 坐标里的起点
        hi = PREFIX + 2 * A_SPAN + gap - 1
        acc = {k: torch.zeros(A_SPAN, device=DEV) for k in ('ce_rep', 'ce_fre', 't1_rep', 't5_rep', 'p_rep')}
        lm_pre = 0.0
        n = 0
        for rep, fre in build_batches(gap):
            ce_r, t1, t5, p = stats(m, rep.cuda())
            ce_f, _, _, _ = stats(m, fre.cuda())
            acc['ce_rep'] += ce_r[:, lo:hi].sum(0)
            acc['ce_fre'] += ce_f[:, lo:hi].sum(0)
            acc['t1_rep'] += t1[:, lo:hi].sum(0)
            acc['t5_rep'] += t5[:, lo:hi].sum(0)
            acc['p_rep'] += p[:, lo:hi].sum(0)
            lm_pre += ce_r[:, :PREFIX + A_SPAN - 1].sum().item()
            n += rep.shape[0]
        res[gap] = {k: (v / n).tolist() for k, v in acc.items()}
        res[gap]['lm_pre'] = lm_pre / (n * (PREFIX + A_SPAN - 1))
    return res


def show(res_d, res_g, title):
    print(title)
    for gap in GAPS:
        d, g = res_d[gap], res_g[gap]
        print('--- gap %d | 前缀+A1 的 LM(CE): dms %.3f  GDN %.3f ---' % (gap, d['lm_pre'], g['lm_pre']))
        print('  k   : ' + ' '.join('%5d' % k for k in range(1, A_SPAN + 1)))
        for name, key, scale in (('CE 重复 dms', 'ce_rep', 1), ('CE 重复 GDN', 'ce_rep', 1),
                                 ('top1 dms %', 't1_rep', 100), ('top1 GDN %', 't1_rep', 100),
                                 ('top5 dms %', 't5_rep', 100), ('top5 GDN %', 't5_rep', 100),
                                 ('P(t) dms %', 'p_rep', 100), ('P(t) GDN %', 'p_rep', 100)):
            src = d if 'dms' in name else g
            print('  %-12s: ' % name + ' '.join('%5.1f' % (v * scale) for v in src[key]))
        for name, sl in (('全部 k=1..24', slice(0, A_SPAN)), ('k>=3（已有 2 个重复线索）', slice(2, A_SPAN))):
            dd = {k: sum(d[k][sl]) / (A_SPAN - sl.start) for k in d if k != 'lm_pre'}
            gg = {k: sum(g[k][sl]) / (A_SPAN - sl.start) for k in g if k != 'lm_pre'}
            print('  [%s] CE重复 dms %.3f / GDN %.3f（差 %+.3f）| top1 %.1f%% / %.1f%% | top5 %.1f%% / %.1f%% | P(t) %.1f%% / %.1f%% | CE新鲜 %.3f / %.3f'
                  % (name, dd['ce_rep'], gg['ce_rep'], dd['ce_rep'] - gg['ce_rep'], dd['t1_rep'] * 100, gg['t1_rep'] * 100,
                     dd['t5_rep'] * 100, gg['t5_rep'] * 100, dd['p_rep'] * 100, gg['p_rep'] * 100, dd['ce_fre'], gg['ce_fre']), flush=True)


d = load_dms()
res_d = run(d, 'dms@160k')
torch.cuda.empty_cache()
g = load_gdn()
res_g = run(g, 'GDN@320k')
del g
torch.cuda.empty_cache()
res_a = run(d, 'dms@160k 侧记忆输出关闭（dm_route→−20）', ablate_side=True)
del d

import json
json_out = {str(gap): {'dms': res_d[gap], 'gdn': res_g[gap], 'dms_side_off': res_a[gap]} for gap in GAPS}
json.dump(json_out, open(r'F:\OpenASH2605\diag_recall.json', 'w', encoding='utf-8'))
print('results saved -> diag_recall.json')

print()
print('################ 汇总 ################')
show(res_d, res_g, '######## dms@160k 对 GDN@320k：重复段逐位置 ########')
print()
print('######## 消融：dms@160k 关闭侧记忆输出（看现有召回有多少来自侧记忆）########')
for gap in GAPS:
    a, b = res_d[gap], res_a[gap]
    sl = slice(2, A_SPAN)
    m = lambda r, k: sum(r[k][sl]) / (A_SPAN - 2)
    print('  gap %-3d | 前缀+A1 CE %.3f → %.3f（%+.3f）| k>=3: CE重复 %.3f → %.3f（%+.3f）| top1 %.1f%% → %.1f%% | CE新鲜 %.3f → %.3f（%+.3f）'
          % (gap, b['lm_pre'], a['lm_pre'], a['lm_pre'] - b['lm_pre'], m(b, 'ce_rep'), m(a, 'ce_rep'), m(a, 'ce_rep') - m(b, 'ce_rep'),
             m(b, 't1_rep') * 100, m(a, 't1_rep') * 100, m(b, 'ce_fre'), m(a, 'ce_fre'), m(a, 'ce_fre') - m(b, 'ce_fre')), flush=True)
print('DIAG RECALL DONE -> diag_recall.json')
