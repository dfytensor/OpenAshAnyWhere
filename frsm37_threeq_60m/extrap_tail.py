# -*- coding: utf-8 -*-
"""extrap_tail.py — extrap_diag.py 没跑完的两节（主脚本在第 4 节末尾的格式串上崩了，前面的结果已在 extrap_diag.out 里）：
   5 与项目同口径的 L=2048 逐位置探针（对照 v35_release/results/pos2048_*.json）   6 各状态 / 各流的范数随位置
   依赖关系与主脚本相同：主线用可重复的 hgrn_torch；FLA 0.6.0 的 chunk_hgrn 只作对照。bash run_extrap_tail.sh"""
import json
import math
import sys
import time

sys.path.insert(0, '/mnt/f/OpenASH2605/frsm37_threeq_60m')
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
import torch.nn.functional as F

import model as M
from fastdata import load_stream
from fla.ops.gla import chunk_gla

FLA_HGRN = M.chunk_hgrn
OUT = '/mnt/f/OpenASH2605/frsm37_threeq_60m'
DEV = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)
VS, HID, NHEAD, NLAYER = 23006, 448, 8, 7
TRAIN_L = 512
lines = []


def P(s=''):
    print(s, flush=True)
    lines.append(s)


def ppl(x):
    return math.exp(float(x))


def hgrn_torch(x, g, initial_state=None, output_final_state=False, BT=128):
    xf, gf = x.float(), g.float()
    B, T, D = xf.shape
    NC = (T + BT - 1) // BT
    Tp = NC * BT
    xp = xf.new_zeros(B, Tp, D); xp[:, :T] = xf
    gp = gf.new_zeros(B, Tp, D); gp[:, :T] = gf
    xp = xp.view(B, NC, BT, D); gp = gp.view(B, NC, BT, D)
    h = xf.new_zeros(B, NC, D)
    if initial_state is not None:
        h = h + initial_state.float()[:, None, :].expand(B, NC, D).clone()
        h[:, 1:] = 0
    c = xf.new_zeros(B, NC, D)
    loc = torch.empty_like(xp); gcc = torch.empty_like(gp)
    for i in range(BT):
        h = torch.exp(gp[:, :, i]) * h + xp[:, :, i]
        c = c + gp[:, :, i]
        loc[:, :, i] = h; gcc[:, :, i] = c
    end, gce = loc[:, :, -1], gcc[:, :, -1]
    carry = xf.new_zeros(B, D)
    ends = []
    for i in range(NC):
        carry = end[:, i] + (torch.exp(gce[:, i]) * carry if i > 0 else 0)
        ends.append(carry)
    prev = torch.cat([xf.new_zeros(B, 1, D), torch.stack(ends, 1)[:, :-1]], 1)
    o = (loc + torch.exp(gcc) * prev[:, :, None, :]).reshape(B, Tp, D)[:, :T]
    return o, o[:, -1].clone()


M.chunk_hgrn = hgrn_torch
m = M.FRSMASHv37(VS, HID, NHEAD, NLAYER).to(DEV)
ck = torch.load(OUT + '/checkpoints/frsm37_60m_pretrain_final.pth', map_location='cpu', weights_only=False)
m.load_state_dict(ck['model'], strict=True)
m.eval()

CAP, HPR, INP = {}, [None] * NLAYER, [None]
TRACE = [False]


def _mk_in(key):
    def h(mod, args):
        CAP[key] = args[0].float().pow(2).mean(-1).sqrt().mean(0)
    return h


def _mk_out(key):
    def h(mod, args, out):
        CAP[key] = out.float().pow(2).mean(-1).sqrt().mean(0)
    return h


def _mk_pre_ss(i):
    def h(mod, args):
        if TRACE[0]:
            HPR[i] = args[0]
    return h


def _h_mem_in(mod, args, out):
    if TRACE[0]:
        INP[0] = out


for _i, _layer in enumerate(m.layers):
    _layer.norm1.register_forward_pre_hook(_mk_in('res_in_L%d' % _i))
    _layer.ssm.register_forward_pre_hook(_mk_pre_ss(_i))
m.final_norm.register_forward_pre_hook(_mk_in('ash_in'))
m.mem_norm.register_forward_pre_hook(_mk_in('mem_in'))
m.mem_norm.register_forward_hook(_mk_out('mem_out'))
m.recall_norm.register_forward_pre_hook(_mk_in('recall_in'))
m.recall_norm.register_forward_hook(_mk_out('recall_out'))
m.fusion_norm.register_forward_pre_hook(_mk_in('fus_in'))
m.fusion_norm.register_forward_hook(_mk_out('fused_out'))
m.mem_input_proj.register_forward_hook(_h_mem_in)


def fwd(m, ids, pe_mode='abs', drop=(), hgrn=hgrn_torch):
    M.chunk_hgrn = hgrn
    try:
        B, T = ids.shape
        pe = m.pe[:T]
        x_emb = m.em(ids) + pe
        h = x_emb
        for layer in m.layers:
            h, _ = layer(h, None)
        x_ash = m.final_norm(h)
        inp_seq = m.mem_input_proj(x_emb)
        H_slow, _ = m.slow_cell(inp_seq, torch.zeros(B, m.D, device=ids.device))
        x_mem = m.mem_norm(m.mem_proj(H_slow))
        recall_out = m.recall(x_emb)
        x_recall = m.recall_norm(recall_out)
        s_ = (x_ash + x_emb) if 'mem' in drop else (x_ash + x_mem + x_emb)
        fused = m.fusion_norm(s_)
        if 'recall' not in drop:
            fused = fused + x_recall
        return m.head(fused)
    finally:
        M.chunk_hgrn = hgrn_torch


def ce_pos(logits, tgt):
    return F.cross_entropy(logits.reshape(-1, VS), tgt.reshape(-1), reduction='none').view(tgt.shape).double()


def eval_windows(wins, bs=6, **kw):
    ce = torch.zeros(len(wins), wins[0].shape[0] - 1, dtype=torch.float64)
    for s in range(0, len(wins), bs):
        ids = torch.stack(wins[s:s + bs]).to(DEV)
        logits = fwd(m, ids[:, :-1], **kw)
        ce[s:s + bs] = ce_pos(logits, ids[:, 1:]).cpu()
    return ce


ids = torch.randint(1, VS, (2, 1024), device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))
a1 = fwd(m, ids); a2 = m(ids)
P('自检：fwd 对 model.forward（都走 hgrn_torch）最大差 %.1e → %s' % ((a1 - a2).abs().max().item(), 'PASS' if (a1 - a2).abs().max().item() == 0.0 else 'FAIL'))

stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
val = stream[-200_000:].clone()
del stream

# ---------------------------------------------------------------- 5 项目同口径 L=2048
L2, BL2 = 2048, 128
st2 = list(range(0, val.shape[0] - L2 - 1, L2 + 1))
w2 = [val[i:i + L2 + 1] for i in st2]
ce2 = eval_windows(w2)
c2 = ce2.mean(0)
ce2f = eval_windows(w2, hgrn=FLA_HGRN).mean(0)
ce2nm = eval_windows(w2, drop=('mem', 'recall')).mean(0)          # 只留主干 + 词嵌入（两条旁路都不进融合）
P('')
P('== 5. 项目同口径 L=2048 逐位置探针（%d 窗口，桶 128；近端 = 位置 0–383，远端 = 1024–2047）==' % len(w2))
P('   FRSMASH v3.7 60M（seq 512 训）: overall %.3f | 近端 %.3f | 远端 %.3f | 远/近 %.3f' % (
    ppl(c2.mean()), ppl(c2[:384].mean()), ppl(c2[1024:].mean()), ppl(c2[1024:].mean()) / ppl(c2[:384].mean())))
P('   同一探针用 FLA 0.6.0 原 kernel: overall %.3f | 近端 %.3f | 远端 %.3f' % (ppl(ce2f.mean()), ppl(ce2f[:384].mean()), ppl(ce2f[1024:].mean())))
P('   去掉两条旁路（慢记忆 + GLA，只剩骨干）: overall %.3f | 近端 %.3f | 远端 %.3f | 远/近 %.3f' % (
    ppl(ce2nm.mean()), ppl(ce2nm[:384].mean()), ppl(ce2nm[1024:].mean()), ppl(ce2nm[1024:].mean()) / ppl(ce2nm[:384].mean())))
P('   逐桶 ppl: %s' % ' '.join('%.2f' % ppl(c2[i * BL2:(i + 1) * BL2].mean()) for i in range(L2 // BL2)))
try:
    for fn in ('pos2048_fair1.json', 'pos2048_lean_dy.json', 'pos2048_gm2.json'):
        src = json.load(open('/mnt/f/OpenASH2605/v35_release/results/' + fn, encoding='utf-8'))
        for key, rec in src.items():
            if key in ('full_v53dy_80k', 'full_gdn_bs32_160k', 'full_v53dmk_160k', 'full_v53dmn_80k', 'full_gdnm2_160k'):
                P('   已归档 %-22s overall %.3f | 近端 %.3f | 远端 %.3f | 远/近 %.3f（%d 参数）' % (
                    key, rec['overall'], rec['near'], rec['far'], rec['far'] / rec['near'], rec['params']))
except Exception as e:                                          # noqa: BLE001
    P('   （已归档数字读不到: %r）' % (e,))

# ---------------------------------------------------------------- 6 状态 / 各流范数随位置
L = 16384
starts = list(range(0, val.shape[0] - L - 1, L + 1))
wins = [val[i:i + L + 1] for i in starts]
NW = len(wins)
P('')
P('== 6. 各状态与各流的 RMS 随位置（%d 个 16K 窗口平均；槽状态 7 层平均）==' % NW)
TRACE[0] = True
cur = {}
gla_state = torch.zeros(NW, 6)
slot_hold_lo = torch.zeros(L, dtype=torch.float64)
for wi, w in enumerate(wins):
    ids = w[:L].to(DEV)[None]                      # 只取前 L 个 token：位置表只有 16384 行
    T = ids.shape[1]
    fwd(m, ids)
    for kk, v in CAP.items():
        cur[kk] = cur.get(kk, 0) + v.double().cpu()
    slot_rms, slot_a, slot_hold = [], [], []
    for i, layer in enumerate(m.layers):
        ssm, x = layer.ssm, HPR[i]
        b_, s_, d_ = x.shape
        ns, ds = ssm.n_slots, ssm.d_sub
        sg = ssm.slot_proj(x).reshape(b_, s_, 4, ns, ds).permute(0, 1, 3, 2, 4)
        af = torch.sigmoid(sg[..., 0, :]); ff = torch.sigmoid(sg[..., 1, :]); i_f = torch.sigmoid(sg[..., 2, :]); cf = torch.tanh(sg[..., 3, :])
        A = af * ff + (1 - af); Bc = af * i_f * cf
        g_t = torch.log(A.permute(0, 2, 1, 3).contiguous().clamp(min=1e-8)).reshape(b_ * ns, s_, ds)
        x_t = Bc.permute(0, 2, 1, 3).contiguous().reshape(b_ * ns, s_, ds)
        Hs, _ = hgrn_torch(x_t, g_t, initial_state=None, output_final_state=True)
        slot_rms.append(Hs.float().pow(2).mean(dim=(0, 2)).sqrt().cpu())
        slot_a.append(A.float().mean(dim=(0, 2, 3)).cpu())
        slot_hold.append((A.float() > 0.99).float().mean(dim=(0, 2, 3)).cpu())
    cur['slot_state'] = cur.get('slot_state', 0) + torch.stack(slot_rms).mean(0).double()
    cur['slot_A'] = cur.get('slot_A', 0) + torch.stack(slot_a).mean(0).double()
    cur['slot_holdfrac'] = cur.get('slot_holdfrac', 0) + torch.stack(slot_hold).mean(0).double()
    sc = m.slow_cell
    z = sc.W_down(INP[0]); A = torch.sigmoid(sc.W_A(z)); Bv = sc.W_B(z)
    Hs, _ = hgrn_torch(Bv, torch.log(A.clamp(min=1e-8)), initial_state=torch.zeros(1, m.D, device=DEV), output_final_state=True)
    cur['slow_state'] = cur.get('slow_state', 0) + Hs.float().pow(2).mean(-1).sqrt()[0].double().cpu()
    cur['slow_A'] = cur.get('slow_A', 0) + A.float().mean(dim=(0, 2)).double().cpu()
    r_ = m.recall
    x_emb = m.em(ids) + m.pe[:T]
    q = r_.q_proj(x_emb).view(1, T, NHEAD, 64); k = r_.k_proj(x_emb).view(1, T, NHEAD, 64)
    v = r_.v_proj(x_emb).view(1, T, NHEAD, 64); g = F.logsigmoid(r_.g_proj(x_emb).float()).view(1, T, NHEAD, 64)
    cur['gla_keep'] = cur.get('gla_keep', 0) + g.exp().mean(dim=(0, 2, 3)).double().cpu()
    for j, Tp in enumerate([512, 1024, 2048, 4096, 8192, 16384]):
        _, st_ = chunk_gla(q[:, :Tp].contiguous(), k[:, :Tp].contiguous(), v[:, :Tp].contiguous(), g[:, :Tp].contiguous(),
                           initial_state=None, output_final_state=True)
        gla_state[wi, j] = st_.float().norm().item()
    HPR[:] = [None] * NLAYER; INP[0] = None
TRACE[0] = False
for kk in cur:
    cur[kk] = cur[kk] / NW
POS_SHOW = [0, 100, 255, 511, 1023, 2047, 4095, 8191, 12000, 16383]
P('   %-22s %s' % ('位置 →', ' '.join('%9d' % p for p in POS_SHOW)))
for key, lab in [('res_in_L0', '残差流 L0 入口'), ('res_in_L6', '残差流 L6 入口'), ('ash_in', 'final_norm 入口'),
                 ('slot_state', '槽状态（递归）'), ('slot_A', '槽衰减 A 均值'), ('slot_holdfrac', 'A>0.99 的占比'),
                 ('slow_state', '慢记忆状态'), ('slow_A', '慢记忆 A 均值'), ('mem_in', 'mem_norm 入口'), ('mem_out', 'mem_norm 出口'),
                 ('gla_keep', 'GLA 每步保留率'), ('recall_in', 'recall_norm 入口'), ('recall_out', 'recall_norm 出口'),
                 ('fus_in', 'fusion_norm 入口'), ('fused_out', 'fusion_norm 出口')]:
    P('   %-22s %s' % (lab, ' '.join('%9.3f' % cur[key][p] for p in POS_SHOW)))
gs = gla_state.mean(0)
P('   GLA 状态的范数（同一序列取前 T 个 token 的末状态）: %s' % ' '.join('%d:%.2f' % (Tp, gs[j]) for j, Tp in enumerate([512, 1024, 2048, 4096, 8192, 16384])))
json.dump({'pos2048': {'buckets': c2.tolist(), 'near': c2[:384].mean().item(), 'far': c2[1024:].mean().item(),
                       'fla060_near': ce2f[:384].mean().item(), 'fla060_far': ce2f[1024:].mean().item(),
                       'backbone_only_near': ce2nm[:384].mean().item(), 'backbone_only_far': ce2nm[1024:].mean().item()},
           'curves': {kk: v.tolist() for kk, v in cur.items()}, 'gla_state_norm': gs.tolist()},
          open(OUT + '/extrap_tail.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open(OUT + '/extrap_tail.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
P('')
P('EXTRAP TAIL DONE')
