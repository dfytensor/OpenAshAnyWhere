# -*- coding: utf-8 -*-
"""diag_gdn_mem_fast3.py — 定位「一步训练里 eager 与融合键的梯度向量差 1.76%（噪声底为 0）」的来源。只读，约 2 分钟。
输出 diag_gdn_mem_fast3.out。
 1) 真实的一步训练（gdnm3 初始化，种子 2024，bs32 × 384，autocast bf16）里逐层抓：键 k、流入 k 的梯度 g、
    c_proj / k_extra 的权重梯度——eager 对融合。
 2) 用抓到的真实 (c, kx, g) 做孤立对比：eager 对融合，并以 float64 的解析梯度为真值，看谁更准。"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                    # noqa: E402
import baseline_gdn_mem as G                                  # noqa: E402
from gdn_mem_fast import enable_fast_keys, keys_fast          # noqa: E402

torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
EAGER_KEYS = G.MemHeads.keys
enable_fast_keys()
FAST_KEYS = G.MemHeads.keys
ORIG_FWD = G.MemHeads.forward
lines = []


def P(s=''):
    print(s, flush=True)
    lines.append(s)


def rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-30)).item()


def ulp_bf16(t):
    return torch.exp2(torch.floor(torch.log2(t.float().abs().clamp_min(1e-30))) - 7)


CAP = {'k': [None] * 5, 'g': [None] * 5, 'c': [None] * 5, 'kx': [None] * 5, 'x': [None] * 5, 'o': [None] * 5, 'e': [None] * 5, 'm': [None] * 5}


def fwd_instrumented(self, x, ids):
    B, S, _ = x.shape
    H, K, D = self.heads, self.kv_dim, self.id_dim
    i = len([t for t in CAP['k'] if t is not None])
    CAP['c'][i] = self.c_proj(self._codebook(ids)).view(B, S, H, D).detach().clone()
    CAP['kx'][i] = self.k_extra(x).view(B, S, H, K - D).detach().clone()
    CAP['x'][i] = x.detach().clone()
    k = self.keys(x, ids)
    if torch.is_autocast_enabled():
        k = k.to(torch.get_autocast_dtype('cuda'))
    CAP['k'][i] = k.detach().clone()
    # backward hooks fire in reverse order, so the gradient is stored by layer index
    k.register_hook(lambda gr, i=i: CAP['g'].__setitem__(i, gr.detach().clone()))
    k_shift = torch.cat([k[:, :1], k[:, :-1]], dim=1)
    g = x.new_zeros((B, S, H), dtype=torch.float32)
    beta = torch.ones((B, S, H), dtype=torch.float32, device=x.device)
    o, _ = G.chunk_gated_delta_rule(q=k, k=k_shift, v=k, g=g, beta=beta, initial_state=None, output_final_state=False,
                                    use_qk_l2norm_in_kernel=False)
    CAP['o'][i] = o.detach().clone()
    out = torch.einsum('bshd,hde->bshe', o, self.W_out.to(o.dtype))
    CAP['e'][i] = out.detach().clone()
    if self.read_norm:
        r = out.float()
        r = r * r.pow(2).mean(dim=2, keepdim=True).add(1e-6).rsqrt()
        out = r.to(o.dtype) * self.gate.to(o.dtype).view(1, 1, 1, -1)
    mo = self.out_proj(out.reshape(B, S, H * D))
    CAP['m'][i] = mo.detach().clone()
    return mo


def use(mode):
    G.MemHeads.keys = EAGER_KEYS if mode == 'eager' else FAST_KEYS


def eager_keys(c, kx, share):
    a = math.sqrt(share)
    cf = c.float() / (c.float().norm(dim=-1, keepdim=True) + 1e-6) * a
    kf = kx.float() / (kx.float().norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(1.0 - share)
    k = torch.cat([cf, kf], dim=-1)
    return k / (k.norm(dim=-1, keepdim=True) + 1e-6)


G.MemHeads.forward = fwd_instrumented
m = build('gdnm3').to(DEV)
m.train()
X = torch.randint(1, G.VOC, (32, 384), device=DEV)
Y = torch.randint(1, G.VOC, (32, 384), device=DEV)
res = {}
for mode in ('eager', 'fast'):
    use(mode)
    for v in CAP.values():
        for i in range(5):
            v[i] = None
    m.zero_grad(set_to_none=True)
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    res[mode] = {k: [t.clone() for t in v] for k, v in CAP.items()}
    res[mode]['grads'] = grads
    P('%-5s loss %.6f | 抓到 %d 层（梯度 %d 层）' % (mode, loss.item(), sum(t is not None for t in CAP['k']),
                                                sum(t is not None for t in CAP['g'])))
G.MemHeads.forward = ORIG_FWD
use('eager')

P('')
P('== 1) 真实的一步训练里，逐层对比（相对差 = ‖fast − eager‖ / ‖eager‖）==')
for i in range(5):
    e, f = res['eager'], res['fast']
    P('   层 %d：键逐位不同 %.3e | 键 %.1e → FLA 输出 o %.1e（逐位不同 %.3e）→ 读出矩阵乘 %.1e → MEM 头输出 %.1e | x（层输入）%.1e | 流入键的梯度 g %.1e' % (
        i, (e['k'][i] != f['k'][i]).float().mean().item(), rel(f['k'][i], e['k'][i]), rel(f['o'][i], e['o'][i]),
        (e['o'][i] != f['o'][i]).float().mean().item(), rel(f['e'][i], e['e'][i]), rel(f['m'][i], e['m'][i]),
        rel(f['x'][i], e['x'][i]), rel(f['g'][i], e['g'][i])))
ge_, gf_ = res['eager']['grads'], res['fast']['grads']
P('   c_proj.weight 梯度的相对差：' + ' '.join('%.2e' % rel(gf_['model.model.layers.%d.attn.mem.c_proj.weight' % i], ge_['model.model.layers.%d.attn.mem.c_proj.weight' % i]) for i in range(5)))
P('   k_extra.weight 梯度的相对差：' + ' '.join('%.2e' % rel(gf_['model.model.layers.%d.attn.mem.k_extra.weight' % i], ge_['model.model.layers.%d.attn.mem.k_extra.weight' % i]) for i in range(5)))

P('')
P('== 1b) 第 0 层：把两版键分别喂给 FLA 的 delta 规则，看它把「键差 1 个末位」放大成多少 ==')


@torch.no_grad()
def fla_of(k):
    ks = torch.cat([k[:, :1], k[:, :-1]], dim=1)
    B, S, H = k.shape[:3]
    return G.chunk_gated_delta_rule(q=k, k=ks, v=k, g=k.new_zeros((B, S, H), dtype=torch.float32),
                                    beta=torch.ones((B, S, H), dtype=torch.float32, device=k.device),
                                    initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)[0]


with AC:
    ke0, kf0 = res['eager']['k'][0], res['fast']['k'][0]
    o1, o2, o3 = fla_of(ke0), fla_of(ke0), fla_of(kf0)
P('   同一份 eager 键跑两次：逐位相同 %.4f%%，相对差 %.1e | eager 键对融合键：键 %.1e → o 相对差 %.1e（逐位不同 %.3e）' % (
    (o1 == o2).float().mean().item() * 100, rel(o2, o1), rel(kf0, ke0), rel(o3, o1), (o1 != o3).float().mean().item()))
# o 的量级与「被改变的那几行」上的差
rows = (ke0 != kf0).any(-1)
d_rows = ((o3.float() - o1.float()).norm(dim=-1) / (o1.float().norm(dim=-1) + 1e-30))[rows]
P('   键被改变的 (批, 位置, 头) 数：%d / %d；这些行上 o 的相对差：中位数 %.2e，最大 %.2e | o 的逐元素 RMS %.2e' % (
    int(rows.sum().item()), rows.numel(), d_rows.median().item() if d_rows.numel() else float('nan'),
    d_rows.max().item() if d_rows.numel() else float('nan'), o1.float().pow(2).mean().sqrt().item()))

P('')
P('== 2) 用抓到的真实 (c, kx, g) 做孤立对比（第 0 层与第 4 层）；真值 = float64 里的同一条 eager 链 ==')
for i in (0, 4):
    c0, kx0, g0 = res['eager']['c'][i], res['eager']['kx'][i], res['eager']['g'][i]
    out = {}
    for name, fn in (('eager', lambda c, kx: eager_keys(c, kx, 0.5).to(torch.bfloat16).float()),
                     ('fast', lambda c, kx: keys_fast(c, kx, 0.5).float()),
                     ('fp64', lambda c, kx: eager_keys(c, kx, 0.5).float())):
        # leaves: bf16 like in the model, or float64 for the reference
        c = c0.double().requires_grad_(True) if name == 'fp64' else c0.clone().requires_grad_(True)
        kx = kx0.double().requires_grad_(True) if name == 'fp64' else kx0.clone().requires_grad_(True)
        (fn(c, kx) * g0.float()).sum().backward()
        out[name] = (c.grad.clone(), kx.grad.clone())
    for j, nm in ((0, 'dc'), (1, 'dkx')):
        e, f, t = out['eager'][j].float(), out['fast'][j].float(), out['fp64'][j].float()
        P('   层 %d %s：eager 对 融合 相对差 %.2e（逐位相同 %.4f%%）| 对 float64 真值的误差：eager %.2e，融合 %.2e | |g|/|d| = %.1e' % (
            i, nm, rel(f, e), (e == f).float().mean().item() * 100, rel(e, t), rel(f, t),
            g0.float().norm().item() / (t.norm().item() + 1e-30)))
open('diag_gdn_mem_fast3.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
