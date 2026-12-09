# -*- coding: utf-8 -*-
"""extrap_diag.py — FRSMASH v3.7（本地 60M，seq 512 单文档训练）的长度外推诊断：ppl 是否不随长度变、靠什么不变、长了以后有没有用。
   在 WSL venv 里跑，GPU 必须空闲：bash run_extrap_diag.sh。全部推理用 fp32（不开 TF32 / autocast）。
   数据与 OpenASH 项目同一个留出切片（pretrain 流末尾 20 万 token；注意 FRSMASH 是在过滤后的全量预训练集上训的，这片多半见过）。

   ⚠ 本 venv 的 FLA 0.6.0 里 chunk_hgrn 的正向 / 反向 kernel_o 跨 chunk 就地读写 carry 行、缺 tl.debug_barrier（上游 main 已补），
     有数据竞争：同一输入两次前向的 logits 最大差 1.3–2.6（extrap_probe.out）。FRSMASH 3.7 每层都调它。这里主线全部换成纯 torch、
     可重复的等价实现 hgrn_torch（同一分块算法，块间传递在 python 循环里做）；带竞争的原 kernel 只作对照变体（fla060_*）。
     不改 venv：OpenASH / GDN 的基线都是这个 FLA 版本跑的（它们不用 chunk_hgrn）。

   0 权重里与长度有关的量   1 自检（hgrn_torch 对 fp64 递推；fwd 对 model.forward 逐位；原 kernel 的不可重复性与反向）
   2 训练长度 L=512 的基准   3 L=16384（32×）逐位置 ppl + 各开关变体   4 同一批目标 token 换上下文长度（远端对近端差分）
   5 与项目同口径的 L=2048 逐位置探针（对照 v35_release/results/pos2048_*.json）   6 各状态 / 各流的范数随位置
"""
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

FLA_HGRN = M.chunk_hgrn            # FLA 0.6.0 的 chunk_hgrn（带竞争的那一个），留作对照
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


def rms(w):
    return w.float().pow(2).mean().sqrt().item()


def hgrn_torch(x, g, initial_state=None, output_final_state=False, BT=128):
    """h_t = exp(g_t)·h_{t-1} + x_t 的分块并行版（纯 torch、fp32、可重复）。与 FLA 的 chunk_hgrn 是同一个分块算法：
       块内从 0 起做局部递推并累计块内衰减 gc；块间在循环里传递末状态；o[t] = local[t] + exp(gc[t])·前一块的末状态。"""
    xf, gf = x.float(), g.float()
    B, T, D = xf.shape
    NC = (T + BT - 1) // BT
    Tp = NC * BT
    xp = xf.new_zeros(B, Tp, D); xp[:, :T] = xf
    gp = gf.new_zeros(B, Tp, D); gp[:, :T] = gf
    xp = xp.view(B, NC, BT, D); gp = gp.view(B, NC, BT, D)
    h = xf.new_zeros(B, NC, D)
    if initial_state is not None:
        h = h + initial_state.float()[:, None, :].expand(B, NC, D).clone()      # 只有第 0 块从初态起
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


def hgrn_seq64(x, g, initial_state=None):
    """fp64 逐步递推，只用来核对 hgrn_torch。"""
    xf, gf = x.double(), g.double()
    h = xf.new_zeros(xf.shape[0], xf.shape[2]) if initial_state is None else initial_state.double().clone()
    out = []
    for t in range(xf.shape[1]):
        h = torch.exp(gf[:, t]) * h + xf[:, t]
        out.append(h)
    return torch.stack(out, 1), h


M.chunk_hgrn = hgrn_torch            # 主线：模型里的两处 chunk_hgrn 都走可重复的实现

m = M.FRSMASHv37(VS, HID, NHEAD, NLAYER).to(DEV)
ck = torch.load(OUT + '/checkpoints/frsm37_60m_pretrain_final.pth', map_location='cpu', weights_only=False)
sd = ck['model']
m.load_state_dict(sd, strict=True)
m.eval()

# ---------------------------------------------------------------- 0 权重
P('== 0. 训练后的权重里与「长度」有关的量 ==')
for k in ck:
    if k != 'model' and not hasattr(ck[k], 'shape'):
        P('  ckpt[%s] = %s' % (k, str(ck[k])[:300]))
P('参数 %d   em %s   pe %s（绝对正弦位置表，只有 16384 行 → 这个模型最多只能跑到 16K）' % (
    sum(v.numel() for v in sd.values()), tuple(sd['em.weight'].shape), tuple(sd['pe'].shape)))
P('RMSNorm 缩放权重的 RMS：层内 norm1 / gen_norm / norm2')
for i in range(NLAYER):
    p = 'layers.%d.' % i
    P('  L%d  %.3f / %.3f / %.3f' % (i, rms(sd[p + 'norm1.weight']), rms(sd[p + 'ssm.gen_norm.weight']), rms(sd[p + 'norm2.weight'])))
for n in ['final_norm.weight', 'mem_norm.weight', 'recall_norm.weight', 'fusion_norm.weight']:
    P('  %-20s RMS %.3f  min %.3f  max %.3f' % (n, rms(sd[n]), sd[n].min().item(), sd[n].max().item()))
P('head.weight RMS %.4f   em.weight RMS %.4f   pe RMS %.4f   slot_proj / combined 权重 RMS（L0）%.4f / %.4f' % (
    rms(sd['head.weight']), rms(sd['em.weight']), rms(sd['pe']),
    rms(sd['layers.0.ssm.slot_proj.weight']), rms(sd['layers.0.ssm.combined.weight'])))
b = sd['slow_cell.W_A.bias'].float()
P('SlowMemory  A = sigmoid(W_A z + bias)，bias 初值 2.0 → 训练后 bias: mean %.4f  min %.4f  max %.4f' % (b.mean(), b.min(), b.max()))
P('SlowMemory  A(bias 项): mean %.5f  min %.5f  max %.5f；A>0.99 的维数 %d / %d；A>0.999 的维数 %d' % (
    b.sigmoid().mean(), b.sigmoid().min(), b.sigmoid().max(), int((b.sigmoid() > 0.99).sum()), b.numel(), int((b.sigmoid() > 0.999).sum())))
P('SlowMemory  W_A.weight RMS %.4f  W_B.weight RMS %.4f  W_B.bias RMS %.4f  W_down.weight RMS %.4f  mem_proj.weight RMS %.4f  alpha(bias) %.3f' % (
    rms(sd['slow_cell.W_A.weight']), rms(sd['slow_cell.W_B.weight']), rms(sd['slow_cell.W_B.bias']),
    rms(sd['slow_cell.W_down.weight']), rms(sd['mem_proj.weight']), sd['slow_cell.W_gate.bias'].sigmoid().item()))
gb = sd['recall.g_proj.bias'].float()
s = gb.sigmoid()
P('GLA recall  g = logsigmoid(g_proj(x))，bias 初值 8.0 → 训练后 bias: mean %.4f  min %.4f  max %.4f' % (gb.mean(), gb.min(), gb.max()))
P('GLA recall  每步保留率 sigmoid(bias): mean %.5f  min %.5f  max %.5f → 时间常数 1/(1-s): mean %.0f  min %.0f  max %.0f token' % (
    s.mean(), s.min(), s.max(), (1 / (1 - s)).mean(), (1 / (1 - s)).min(), (1 / (1 - s)).max()))
P('GLA recall  g_proj.weight RMS %.4f  q/k/v/out_proj RMS %.4f %.4f %.4f %.4f' % (
    rms(sd['recall.g_proj.weight']), rms(sd['recall.q_proj.weight']), rms(sd['recall.k_proj.weight']),
    rms(sd['recall.v_proj.weight']), rms(sd['recall.out_proj.weight'])))
P('有没有 v3.6 的 fusion_gate: %s' % [k for k in sd if 'fusion_gate' in k])

# ---------------------------------------------------------------- fwd + 钩子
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


def N(n, x, key, freeze, ref):
    """RMSNorm；key 在 freeze 里时除数换成参考值（训练长度内 L=512 的平均逐 token RMS）——幅度随长度的变化就不再被归一化吃掉。"""
    if key in freeze:
        return x / ref[key + '_in'] * n.weight        # REF 的键是钩子的名字（*_in）
    return n(x)


def fwd(m, ids, pe_mode='abs', freeze=(), ref=None, drop=(), hgrn=hgrn_torch):
    """与 FRSMASHv37.forward 同构，带开关。pe_mode: abs | wrap（t>=512 用 pe[t % 512]）| zero_far（t>=512 的 PE 置零）| zero（全置零）。
       drop: 'mem' / 'recall' —— 该路不进融合。hgrn：模型里两处递推用哪个实现。"""
    M.chunk_hgrn = hgrn
    try:
        B, T = ids.shape
        dt = m.head.weight.dtype
        if pe_mode == 'abs':
            pe = m.pe[:T]
        else:
            pos = torch.arange(T, device=ids.device)
            if pe_mode == 'wrap':
                pe = m.pe[torch.where(pos >= TRAIN_L, pos % TRAIN_L, pos)]
            elif pe_mode == 'zero_far':
                pe = m.pe[pos] * (pos < TRAIN_L).to(dt)[:, None]
            elif pe_mode == 'zero':
                pe = m.pe.new_zeros((T, m.D))
            else:
                raise ValueError(pe_mode)
        x_emb = m.em(ids).to(dt) + pe.to(dt)
        h = x_emb
        for layer in m.layers:
            h, _ = layer(h, None)
        x_ash = N(m.final_norm, h, 'ash', freeze, ref)
        inp_seq = m.mem_input_proj(x_emb)
        H_slow, _ = m.slow_cell(inp_seq, torch.zeros(B, m.D, device=ids.device, dtype=dt))
        x_mem = N(m.mem_norm, m.mem_proj(H_slow), 'mem', freeze, ref)
        recall_out = m.recall(x_emb)
        x_recall = N(m.recall_norm, recall_out, 'recall', freeze, ref)
        s_ = (x_ash + x_emb) if 'mem' in drop else (x_ash + x_mem + x_emb)
        fused = N(m.fusion_norm, s_, 'fus', freeze, ref)
        if 'recall' not in drop:
            fused = fused + x_recall
        return m.head(fused)
    finally:
        M.chunk_hgrn = hgrn_torch


def ce_pos(logits, tgt):
    return F.cross_entropy(logits.reshape(-1, VS), tgt.reshape(-1), reduction='none').view(tgt.shape).double()


# ---------------------------------------------------------------- 1 自检
P('')
P('== 1. 自检 ==')
gen = torch.Generator(device=DEV).manual_seed(0)
x_ = torch.randn(3, 700, 50, device=DEV); g_ = -torch.rand(3, 700, 50, device=DEV, generator=gen) * 3
h0_ = torch.randn(3, 50, device=DEV, generator=gen)
o_t, f_t = hgrn_torch(x_, g_, initial_state=h0_, output_final_state=True)
o_r, f_r = hgrn_seq64(x_, g_, initial_state=h0_)
P('1a) hgrn_torch 对 fp64 逐步递推：相对误差 %.2e（末状态 %.2e）' % (
    ((o_t.double() - o_r).norm() / o_r.norm()).item(), ((f_t.double() - f_r).norm() / f_r.norm()).item()))
o_f = [FLA_HGRN(x_, g_, initial_state=h0_, output_final_state=True)[0] for _ in range(6)]
P('1b) FLA 0.6.0 的 chunk_hgrn 同一输入 6 次：第 1 块（位置 0–127）对 hgrn_torch 的最大差 %s' % ' '.join(
    '%.1e' % (o[:, :128] - o_t[:, :128]).abs().max().item() for o in o_f))
P('    第 2 块起（位置 128–699）对 hgrn_torch 的最大差 %s   （递推值的量级 max %.2f）' % (
    ' '.join('%.1e' % (o[:, 128:] - o_t[:, 128:]).abs().max().item() for o in o_f), o_t.abs().max().item()))
per = [(o[:, 128:] - o_t[:, 128:]).abs().amax(dim=(0, 2)) for o in o_f]                 # 每个位置 6 次里的最大偏差
P('    每个 chunk 的最大偏差（块 1–4，6 次里最大）: %s' % ' '.join(
    '%.1e' % torch.stack(per)[:, i * 128:(i + 1) * 128].max().item() for i in range(1, 5)))
with torch.enable_grad():
    xg = x_.clone().requires_grad_(); gg = g_.clone().requires_grad_(); hg = h0_.clone().requires_grad_()
    o, fs = hgrn_torch(xg, gg, initial_state=hg, output_final_state=True)
    o.square().sum().backward()
    ref_g = (xg.grad.clone(), gg.grad.clone(), hg.grad.clone())
    outs = []
    for _ in range(6):
        xg = x_.clone().requires_grad_(); gg = g_.clone().requires_grad_(); hg = h0_.clone().requires_grad_()
        o, fs = FLA_HGRN(xg, gg, initial_state=hg, output_final_state=True)
        o.square().sum().backward()            # 只对输出求和：FLA 0.6.0 不回传末状态的梯度（上游 main 已补），训练里末状态也不参与损失
        outs.append((xg.grad.clone(), gg.grad.clone(), None if hg.grad is None else hg.grad.clone()))
for j, nm in enumerate(['dx', 'dg', 'dh0']):
    if outs[0][j] is None:
        P('1c) 反向 dh0：FLA 0.6.0 不回传初态的梯度（上游 main 已补）；FRSMASH 训练里初态恒为零，不受影响')
        continue
    err = max((o[j] - ref_g[j]).norm().item() / ref_g[j].norm().item() for o in outs)
    spread = max((a[j] - b[j]).norm().item() / ref_g[j].norm().item() for i_, a in enumerate(outs) for b in outs[i_:])
    P('1c) 反向 %s：FLA 0.6.0 对可重复实现的相对误差（6 次里最大）%.2e；6 次之间的相对离散 %.2e' % (nm, err, spread))
torch.cuda.synchronize()
ids = torch.randint(1, VS, (2, 2048), device=DEV, generator=gen)
a1 = m(ids).clone(); a2 = m(ids).clone(); a3 = fwd(m, ids).clone()
P('1d) 换成 hgrn_torch 后：model.forward 两次的最大差 %.1e；fwd（基准开关）对 model.forward 的最大差 %.1e → %s' % (
    (a1 - a2).abs().max().item(), (a1 - a3).abs().max().item(), 'PASS' if (a1 - a2).abs().max().item() == 0.0 and (a1 - a3).abs().max().item() == 0.0 else 'FAIL'))
assert (a1 - a2).abs().max().item() == 0.0 and (a1 - a3).abs().max().item() == 0.0
r1 = fwd(m, ids, hgrn=FLA_HGRN); r2 = fwd(m, ids, hgrn=FLA_HGRN)
P('1e) 同一输入（随机 token，T=2048）：FLA 0.6.0 原 kernel 两次前向的最大 logit 差 %.3f；原 kernel 对 hgrn_torch 的最大 logit 差 %.3f / %.3f（|logit| 最大 %.2f）' % (
    (r1 - r2).abs().max().item(), (r1 - a3).abs().max().item(), (r2 - a3).abs().max().item(), a3.abs().max().item()))
# chunk_gla 的逐位置正确性（fp64 逐步递推）
q = torch.randn(1, 300, 2, 16, device=DEV, generator=gen); k = torch.randn(1, 300, 2, 16, device=DEV, generator=gen)
v = torch.randn(1, 300, 2, 16, device=DEV, generator=gen); lg = F.logsigmoid(torch.randn(1, 300, 2, 16, device=DEV, generator=gen) + 3.0)
o_g = chunk_gla(q, k, v, lg, initial_state=None, output_final_state=False)[0]      # 这个版本无论是否要末状态都返回 (o, state)
S = q.new_zeros(1, 2, 16, 16, dtype=torch.float64); ref = []
for t in range(300):
    S = S * lg[:, t].double().exp()[..., None] + torch.einsum('bhk,bhj->bhkj', k[:, t].double(), v[:, t].double())
    ref.append(torch.einsum('bhk,bhkj->bhj', q[:, t].double(), S) * 16 ** -0.5)
ref = torch.stack(ref, 1)
P('1f) chunk_gla 对 fp64 逐步递推（逐位置）：相对误差 %.2e' % ((o_g.double() - ref).norm() / ref.norm()).item())

# ---------------------------------------------------------------- 数据
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
val = stream[-200_000:].clone()
del stream
assert int(val.max()) < VS and int(val.min()) >= 0
P('留出切片 %d token（与 OpenASH 项目 probe_pos2048 同一片、同取窗方式）' % val.shape[0])

# ---------------------------------------------------------------- 2 L=512 基准
P('')
L0 = TRAIN_L
st0 = list(range(0, val.shape[0] - L0 - 1, L0 + 1))
w0 = [val[i:i + L0 + 1] for i in st0]


def eval_windows(wins, bs=16, **kw):
    ce = torch.zeros(len(wins), wins[0].shape[0] - 1, dtype=torch.float64)
    for s in range(0, len(wins), bs):
        ids = torch.stack(wins[s:s + bs]).to(DEV)
        logits = fwd(m, ids[:, :-1], **kw)
        ce[s:s + bs] = ce_pos(logits, ids[:, 1:]).cpu()
    return ce


acc = {}
ce0 = eval_windows(w0)
for key in ('mem_in', 'recall_in', 'ash_in', 'fus_in'):
    acc[key] = CAP[key].double()        # 最后一批的值只用来填 REF 的键；下面重算平均值
REF = {}
for key in ('mem_in', 'recall_in', 'ash_in', 'fus_in'):
    tot = 0.0
    n_b = 0
    for s in range(0, len(w0), 16):
        ids = torch.stack(w0[s:s + 16]).to(DEV)
        fwd(m, ids[:, :-1])
        tot += CAP[key].double().sum().item()          # CAP 是「逐位置、对 batch 取平均」的 RMS：要除以批数 × L0，不是窗口数 × L0
        n_b += 1
    REF[key] = tot / (n_b * L0)
ce0_fla = eval_windows(w0, hgrn=FLA_HGRN)
ce0_fla2 = eval_windows(w0, hgrn=FLA_HGRN)
P('== 2. 训练长度 L=512：%d 个不重叠窗口' % len(w0))
P('   ppl %.3f（CE %.4f）| 位置桶（每 64）CE: %s' % (
    ppl(ce0.mean()), ce0.mean(), ' '.join('%.3f' % ce0[:, i * 64:(i + 1) * 64].mean() for i in range(8))))
P('   FLA 0.6.0 原 kernel（带竞争）两次: ppl %.3f / %.3f（对可重复实现 %+.2f%% / %+.2f%%）| 位置 0–127 两次的最大 CE 差 %.1e，位置 128–511 %.1e' % (
    ppl(ce0_fla.mean()), ppl(ce0_fla2.mean()), (ppl(ce0_fla.mean()) / ppl(ce0.mean()) - 1) * 100, (ppl(ce0_fla2.mean()) / ppl(ce0.mean()) - 1) * 100,
    (ce0_fla - ce0_fla2)[:, :128].abs().max().item(), (ce0_fla - ce0_fla2)[:, 128:].abs().max().item()))
P('   归一化前各流的逐 token RMS（位置 0–511 平均）: mem_norm 入口 %.3f | recall_norm 入口 %.3f | final_norm 入口（残差流）%.3f | fusion_norm 入口 %.3f' % (
    REF['mem_in'], REF['recall_in'], REF['ash_in'], REF['fus_in']))

# ---------------------------------------------------------------- 3 L=16384
L = 16384
starts = list(range(0, val.shape[0] - L - 1, L + 1))
wins = [val[i:i + L + 1] for i in starts]
NW = len(wins)
P('')
P('== 3. L=16384（32× 训练长度）：%d 个不重叠窗口；位置桶每 1024 ==' % NW)
RES = {}
POS_SHOW = [0, 100, 255, 511, 1023, 2047, 4095, 8191, 12000, 16383]


def eval16(name, bs=3, **kw):
    ce = torch.zeros(NW, L, dtype=torch.float64)
    mx = torch.zeros(L, dtype=torch.float64)
    en = torch.zeros(L, dtype=torch.float64)
    t0 = time.time()
    for s in range(0, NW, bs):
        ids = torch.stack(wins[s:s + bs]).to(DEV)
        logits = fwd(m, ids[:, :-1], **kw)
        ce[s:s + bs] = ce_pos(logits, ids[:, 1:]).cpu()
        lf = logits.float()
        mx += lf.max(-1).values.double().sum(0).cpu()
        pr = lf.softmax(-1)
        en += -(pr * pr.clamp_min(1e-30).log()).sum(-1).double().sum(0).cpu()
        del logits, lf, pr
    RES[name] = dict(ce=ce, mx=mx / NW, en=en / NW, sec=time.time() - t0)
    return RES[name]


def show16(name, r):
    ce = r['ce'].mean(0)
    near, far = ce[:TRAIN_L].mean(), ce[4096:].mean()
    pre = ' '.join('%d:%.3f' % (Lp, ppl(ce[:Lp].mean())) for Lp in [512, 1024, 2048, 4096, 8192, 16384])
    P('%-18s 位置 0–511 ppl %6.3f | 4096–16383 ppl %6.3f | 远/近 %.3f | 整体 %6.3f | 前 L 个位置的整体 ppl: %s' % (
        name, ppl(near), ppl(far), ppl(far) / ppl(near), ppl(ce.mean()), pre))
    P('%-18s   桶（每 1024）ppl: %s' % ('', ' '.join('%.2f' % ppl(ce[i * 1024:(i + 1) * 1024].mean()) for i in range(16))))


r = eval16('base')
show16('base（原样）', r)
P('   预测熵（nats）随位置: %s' % ' '.join('%d:%.3f' % (p, r['en'][p]) for p in POS_SHOW))
P('   最大 logit 随位置:   %s' % ' '.join('%d:%.2f' % (p, r['mx'][p]) for p in POS_SHOW))
for name, kw in [('fla060_racy_1', dict(hgrn=FLA_HGRN)), ('fla060_racy_2', dict(hgrn=FLA_HGRN)),
                 ('freeze_mem', dict(freeze=('mem',))), ('freeze_recall', dict(freeze=('recall',))),
                 ('freeze_ash', dict(freeze=('ash',))), ('freeze_fus', dict(freeze=('fus',))),
                 ('freeze_all4', dict(freeze=('mem', 'recall', 'ash', 'fus'))),
                 ('pe_wrap', dict(pe_mode='wrap')), ('pe_zero_far', dict(pe_mode='zero_far')), ('pe_zero_all', dict(pe_mode='zero')),
                 ('drop_mem', dict(drop=('mem',))), ('drop_recall', dict(drop=('recall',)))]:
    show16(name + ' ', eval16(name, ref=REF, **kw))
P('   （fla060_racy = 用 FLA 0.6.0 原本的 chunk_hgrn，跑两遍；freeze_* = 该 RMSNorm 的除数冻结成 L=512 时的值；')
P('    pe_wrap = 512 以后的位置编码绕回 0–511；pe_zero_far = 512 以后不加位置编码；pe_zero_all = 全程不加位置编码；drop_* = 该路不进融合）')

# ---------------------------------------------------------------- 4 同目标换上下文长度
P('')
P('== 4. 同一批目标 token（每个 16K 窗口的最后 512 个），只换上下文长度 W（远端对近端差分）==')
TAIL = [512, 1024, 2048, 4096, 8192, 16384]
o_last = L - 512
CTX = {}
for mode, kw in [('base', {}), ('pe_wrap', dict(pe_mode='wrap')), ('fla060_racy', dict(hgrn=FLA_HGRN))]:
    cc = torch.zeros(NW, len(TAIL), dtype=torch.float64)
    for j, W in enumerate(TAIL):
        for s in range(0, NW, 3):
            ids = torch.stack([w[o_last + 512 - W:o_last + 513] for w in wins[s:s + 3]]).to(DEV)
            logits = fwd(m, ids[:, :-1], **kw)
            cc[s:s + 3, j] = ce_pos(logits, ids[:, 1:])[:, W - 512:].mean(-1).cpu()
    CTX[mode] = cc
    P('%-12s W:        %s' % (mode, ' '.join('%12d' % W for W in TAIL)))
    P('%-12s ppl:      %s' % ('', ' '.join('%12.3f' % ppl(cc[:, j].mean()) for j in range(len(TAIL)))))
    P('%-12s 对 W=512: %s' % ('', ' '.join('%+11.2f%%' % ((ppl(cc[:, j].mean()) / ppl(cc[:, 0].mean()) - 1) * 100) for j in range(len(TAIL)))))
    dd = cc[:, -1] - cc[:, 0]
    P('%-12s 逐窗口 W=16384 减 W=512（nats）: mean %+.4f  sd %.4f  变好的窗口 %d/%d' % ('', dd.mean(), dd.std(unbiased=False), int((dd < 0).sum()), NW))

P('   全窗口配对：每个 512 目标块在「长上下文里」（位置 o..o+511）对「单独成段」（位置 0..511）的 ppl 比值，按 o 聚合')
fresh = torch.zeros(NW, 31, dtype=torch.float64)
for kk in range(1, 32):
    ids = torch.stack([w[512 * kk:512 * kk + 513] for w in wins]).to(DEV)          # 12 个窗口的目标块拼成一批
    logits = fwd(m, ids[:, :-1])
    fresh[:, kk - 1] = ce_pos(logits, ids[:, 1:]).mean(-1).cpu()
full = r['ce'].view(NW, 32, 512)[:, 1:, :].mean(-1)
ratio = (full / fresh).log().exp()
P('     o（目标块起点）:     %s' % ' '.join('%6d' % (512 * kk) for kk in range(1, 32, 3)))
P('     长上下文/单独 ppl:   %s' % ' '.join('%6.3f' % ratio[:, kk - 1].mean() for kk in range(1, 32, 3)))
P('   全部 31×%d 块: 几何均值 %.4f；长上下文更好的块 %d / %d；o>=4096 的块: %.4f' % (
    NW, ratio.log().mean().exp().item(), int((ratio < 1).sum()), ratio.numel(), ratio[:, 7:].log().mean().exp().item()))

# ---------------------------------------------------------------- 5 项目同口径 L=2048
L2, BL2 = 2048, 128
st2 = list(range(0, val.shape[0] - L2 - 1, L2 + 1))
w2 = [val[i:i + L2 + 1] for i in st2]
ce2 = eval_windows(w2, bs=6)
c2 = ce2.mean(0)
ce2f = eval_windows(w2, bs=6, hgrn=FLA_HGRN).mean(0)
P('')
P('== 5. 项目同口径 L=2048 逐位置探针（%d 窗口，桶 128；近端 = 位置 0–383，远端 = 1024–2047）==' % len(w2))
P('   FRSMASH v3.7 60M（seq 512 训）: overall %.3f | 近端 %.3f | 远端 %.3f   ｜ 同一探针用 FLA 0.6.0 原 kernel: overall %.3f | 近端 %.3f | 远端 %.3f' % (
    ppl(c2.mean()), ppl(c2[:384].mean()), ppl(c2[1024:].mean()), ppl(ce2f.mean()), ppl(ce2f[:384].mean()), ppl(ce2f[1024:].mean())))
P('   逐桶: %s' % ' '.join('%.3f' % ppl(c2[i * BL2:(i + 1) * BL2].mean()) for i in range(L2 // BL2)))
try:
    arch = json.load(open('/mnt/f/OpenASH2605/v35_release/results/pos2048_gm2.json', encoding='utf-8'))
    arch2 = json.load(open('/mnt/f/OpenASH2605/v35_release/results/pos2048_fair1.json', encoding='utf-8'))
    arch3 = json.load(open('/mnt/f/OpenASH2605/v35_release/results/pos2048_lean_dy.json', encoding='utf-8'))
    for src in (arch3, arch, arch2):
        for key, rec in src.items():
            P('   已归档 %-22s overall %.3f | 近端 %.3f | 远端 %.3f（%d 参数）' % (key, rec['overall'], rec['near'], rec['far'], rec['params']))
except Exception as e:                                          # noqa: BLE001
    P('   （已归档数字读不到: %r）' % (e,))

# ---------------------------------------------------------------- 6 状态 / 各流范数随位置
P('')
P('== 6. 各状态与各流的 RMS 随位置（%d 个 16K 窗口平均；槽状态 7 层平均）==' % NW)
TRACE[0] = True
cur = {}
gla_state = torch.zeros(NW, 6)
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
P('   %-18s %s' % ('位置 →', ' '.join('%9d' % p for p in POS_SHOW)))
for key, lab in [('res_in_L0', '残差流 L0 入口'), ('res_in_L6', '残差流 L6 入口'), ('ash_in', 'final_norm 入口'),
                 ('slot_state', '槽状态（递归）'), ('slot_A', '槽衰减 A 均值'), ('slot_holdfrac', 'A>0.99 的占比'),
                 ('slow_state', '慢记忆状态'), ('slow_A', '慢记忆 A 均值'), ('mem_in', 'mem_norm 入口'), ('mem_out', 'mem_norm 出口'),
                 ('gla_keep', 'GLA 每步保留率'), ('recall_in', 'recall_norm 入口'), ('recall_out', 'recall_norm 出口'),
                 ('fus_in', 'fusion_norm 入口'), ('fused_out', 'fusion_norm 出口')]:
    P('   %-18s %s' % (lab, ' '.join('%9.3f' % cur[key][p] for p in POS_SHOW)))
gs = gla_state.mean(0)
P('   GLA 状态的范数（同一序列取前 T 个 token 的末状态）: %s' % ' '.join('%d:%.2f' % (Tp, gs[j]) for j, Tp in enumerate([512, 1024, 2048, 4096, 8192, 16384])))

json.dump({'ppl512': ppl(ce0.mean()), 'ppl512_fla060': [ppl(ce0_fla.mean()), ppl(ce0_fla2.mean())],
           'buckets512': [ce0[:, i * 64:(i + 1) * 64].mean().item() for i in range(8)],
           'ref_rms': {kk: v for kk, v in REF.items()},
           'variants': {n: {'buckets1024': [r_['ce'].mean(0)[i * 1024:(i + 1) * 1024].mean().item() for i in range(16)],
                            'near': r_['ce'].mean(0)[:512].mean().item(), 'far': r_['ce'].mean(0)[4096:].mean().item(),
                            'overall': r_['ce'].mean().item()} for n, r_ in RES.items()},
           'ctx_tail': {mode: CTX[mode].tolist() for mode in CTX}, 'paired_ratio': ratio.tolist(),
           'pos2048': {'buckets': c2.tolist(), 'near': c2[:384].mean().item(), 'far': c2[1024:].mean().item(),
                       'fla060_near': ce2f[:384].mean().item(), 'fla060_far': ce2f[1024:].mean().item()},
           'curves': {kk: v.tolist() for kk, v in cur.items()}, 'gla_state_norm': gs.tolist()},
          open(OUT + '/extrap_diag.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open(OUT + '/extrap_diag.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
P('')
P('EXTRAP DIAG DONE')
