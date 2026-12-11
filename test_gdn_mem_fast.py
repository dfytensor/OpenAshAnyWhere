# -*- coding: utf-8 -*-
"""test_gdn_mem_fast.py — gdn_mem_fast.py（MEM 头键构成的融合实现）在 GPU 上的验收。GPU 空闲时约 5 分钟。输出 test_gdn_mem_fast.out。
   1) kernel 级：真实形状（36,864 行 × 96 / 160）下对 eager 与 float64 真值——fp32 的相对误差；bf16 下前向与 eager 的舍入结果逐位相同 ≥ 99.9% 且最远 1 个末位，梯度对真值的误差不大于 eager 的（相消大的元素上两边各有 fp32 舍入误差，不能逐元素卡 1 个末位）。
   2) 旧权重回归：gdnm3@160k（GM-3 的最终权重）在官方口径下（autocast bf16、不开加速开关、同一份语料）eager 对融合版：
      @384、召回 gain（与官方 bench 的 Test B 逐字相同的探针）、logits 的最大差。
   3) 从初始化（种子 2024）走一步训练：loss 与梯度向量；eager、融合、eager 的等价改写各跑两次、交替进行——同一种实现两次运行之间是噪声底，等价改写对 eager 的差是「舍入级改动会造成多大差」的尺度，融合对 eager 的差与它比；另在真实输入上比键的梯度对 float64 真值的误差。
   4) 同进程交替计时：gdnm3 的 eager / 融合版一步训练，以及 GDN 公平配方（arch gdn）作参照；四轮，报最小值与中位数。"""
import math
import os
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import baseline_gdn_mem as G                                       # noqa: E402
from gdn_mem_fast import keys_fast, enable_fast_keys               # noqa: E402

torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
E = '/mnt/e/OpenASH_loom/'
GAPS = [32, 64, 128, 256, 384]
lines = []


def P(s=''):
    print(s, flush=True)
    lines.append(s)


def eager(c, kx, share):
    a = math.sqrt(share)
    cf = c.float() / (c.float().norm(dim=-1, keepdim=True) + 1e-6) * a
    kf = kx.float() / (kx.float().norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(1.0 - share)
    k = torch.cat([cf, kf], dim=-1)
    return k / (k.norm(dim=-1, keepdim=True) + 1e-6)


def eager64(c, kx, share):
    """The eager chain evaluated in the dtype of its inputs; with float64 inputs it is the reference."""
    a = math.sqrt(share)
    cf = c / (c.norm(dim=-1, keepdim=True) + 1e-6) * a
    kf = kx / (kx.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(1.0 - share)
    k = torch.cat([cf, kf], dim=-1)
    return k / (k.norm(dim=-1, keepdim=True) + 1e-6)


def relerr(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def max_ulp_bf16(a, b):
    """Largest distance between `a` and the bf16 tensor `b`, in units of the last bit of `b`."""
    ulp = torch.exp2(torch.floor(torch.log2(b.float().abs().clamp_min(1e-30))) - 7)
    return ((a.float() - b.float()).abs() / ulp).max().item()


EAGER_KEYS = G.MemHeads.keys


def alt_keys(self, x, ids):
    """eager 的另一种等价写法：只把「先除后乘」换成「先乘后除」，数学上相同，fp32 的舍入不同。
    用作第 3 节的对照：一次舍入上的等价改写会让整模型的梯度差多少。"""
    B, S, _ = x.shape
    H, K, D = self.heads, self.kv_dim, self.id_dim
    c = self.c_proj(self._codebook(ids)).view(B, S, H, D)
    kx = self.k_extra(x).view(B, S, H, K - D)
    a, b = math.sqrt(self.identity_share), math.sqrt(1.0 - self.identity_share)
    cf = c.float() * (a / (c.float().norm(dim=-1, keepdim=True) + 1e-6))
    kf = kx.float() * (b / (kx.float().norm(dim=-1, keepdim=True) + 1e-6))
    k = torch.cat([cf, kf], dim=-1)
    return k / (k.norm(dim=-1, keepdim=True) + 1e-6)


FAST_KEYS = None
enable_fast_keys()
FAST_KEYS = G.MemHeads.keys
assert FAST_KEYS is not EAGER_KEYS
KEYS = {'eager': EAGER_KEYS, 'fast': FAST_KEYS, 'alt': alt_keys}


def use(mode):
    G.MemHeads.keys = KEYS[mode]


use('eager')

ok = True
# ---------------------------------------------------------------- 1) kernel 级
P('== 1. kernel 级（真实形状 %d 行）==' % (32 * 384 * 3))
for dtype in (torch.float32, torch.bfloat16):
    c0 = (torch.randn(36864, 96, device=DEV) * 0.02).to(dtype)
    kx0 = torch.randn(36864, 160, device=DEV).to(dtype)
    gq = torch.randn(36864, 256, device=DEV).to(dtype).float()
    gc, gk = c0.float().clone().requires_grad_(), kx0.float().clone().requires_grad_()
    (eager(gc, gk, 0.5).to(dtype).float() * gq).sum().backward()
    c2, kx2 = c0.clone().requires_grad_(), kx0.clone().requires_grad_()
    (keys_fast(c2, kx2, 0.5).float() * gq).sum().backward()
    ref = eager(c0.float(), kx0.float(), 0.5)
    kf = keys_fast(c0, kx0, 0.5)
    # the same eager chain in float64 is the reference: where the gradient cancels heavily, both implementations carry
    # fp32 rounding errors that are large relative to the small result, so each is judged against the reference
    c64, kx64 = c0.double().requires_grad_(), kx0.double().requires_grad_()
    (eager64(c64, kx64, 0.5) * gq.double()).sum().backward()
    ref64 = eager64(c0.double(), kx0.double(), 0.5)
    e32 = relerr(kf.float(), ref)
    rb, gbc, gbk = ref.to(dtype), gc.grad.to(dtype), gk.grad.to(dtype)
    same_f = (kf == rb).float().mean().item()
    same_g = min((c2.grad == gbc).float().mean().item(), (kx2.grad == gbk).float().mean().item())
    u_f = max_ulp_bf16(kf, rb)
    u_g = max(max_ulp_bf16(c2.grad, gbc), max_ulp_bf16(kx2.grad, gbk))
    err_f = (relerr(rb.float(), ref64.float()), relerr(kf.float(), ref64.float()))
    err_g = (max(relerr(gbc.float(), c64.grad.float()), relerr(gbk.float(), kx64.grad.float())),
             max(relerr(c2.grad.float(), c64.grad.float()), relerr(kx2.grad.float(), kx64.grad.float())))
    # fp32: the relative error against eager. bf16: bitwise equal to the rounded eager result for 99.9% of the elements
    # and within one last bit of it for the forward; the gradient at least as accurate as eager against the reference
    if dtype is torch.bfloat16:
        good = same_f >= 0.999 and u_f <= 1.0 and same_g >= 0.999 and err_g[1] <= 1.05 * err_g[0] and err_g[1] < 5e-3
    else:
        good = e32 < 1e-5
    ok &= good
    P('   %-15s 对 eager：rel.err %.2e | 与 eager 的舍入结果逐位相同：前向 %.4f%% 梯度 %.4f%% | 前向离它最远 %.2f 个末位' % (
        str(dtype), e32, same_f * 100, same_g * 100, u_f))
    P('   %-15s 对 float64 真值的相对误差：前向 eager %.2e 融合 %.2e | 梯度 eager %.2e 融合 %.2e → %s' % (
        '', err_f[0], err_f[1], err_g[0], err_g[1], 'PASS' if good else 'FAIL'))
del c0, kx0, gc, gk, c2, kx2, ref, kf
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2) 旧权重回归
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.cuda()
val_stream = stream[-200_000:]


@torch.no_grad()
def per_token_ce(m, ids):
    with AC:
        logits, _ = m(ids)
    torch.cuda.synchronize()
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    torch.cuda.synchronize()
    return -lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def eval_len(m, L=384, n_win=512, bs=32):
    n = min(n_win, (val_stream.shape[0] - 1) // (L + 1))
    stride = max(1, (val_stream.shape[0] - L - 1) // n)
    starts = torch.arange(0, n, device=DEV) * stride
    tot = cnt = 0.0
    for s in range(0, n, bs):
        win = torch.stack([val_stream[i:i + L + 1] for i in starts[s:s + bs].tolist()])
        with AC:
            loss, _ = m.forward_loss(win[:, :L], win[:, 1:], fused_ce=True)
        torch.cuda.synchronize()
        tot += loss.item() * L * win.shape[0]
        cnt += L * win.shape[0]
    return math.exp(tot / cnt)


@torch.no_grad()
def recall(m):
    out = {}
    A_SPAN, PREFIX, BS, NBATCH = 24, 64, 16, 6
    for gap in GAPS:
        gen = torch.Generator(device='cpu').manual_seed(99)
        seq_len = PREFIX + A_SPAN + gap + A_SPAN
        ce_r_sum = ce_f_sum = 0.0
        n = 0
        lo, hi = PREFIX + A_SPAN + gap - 1, PREFIX + 2 * A_SPAN + gap - 1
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
            ce_r_sum += per_token_ce(m, torch.stack(rep))[:, lo:hi].sum().item()
            ce_f_sum += per_token_ce(m, torch.stack(fre))[:, lo:hi].sum().item()
            n += BS * (hi - lo)
        out[gap] = ce_f_sum / n - ce_r_sum / n
    return out


P('')
P('== 2. 旧权重回归：gdnm3@160k，官方口径（autocast bf16、不开加速开关）==')
torch.manual_seed(2024)
m = build('gdnm3').to(DEV)
m.load_state_dict(torch.load(E + 'full_gdnm3_160k/model.pt', map_location='cpu', weights_only=True), strict=True)
m.eval()
res = {}
probe = torch.stack([val_stream[i:i + 385] for i in range(0, 200000 - 385, 25000)][:8]).cuda()
for mode in ('eager', 'fast'):
    use(mode)
    ppl = eval_len(m)
    rec = recall(m)
    with torch.no_grad(), AC:
        logits, _ = m(probe[:, :-1].contiguous())
    res[mode] = (ppl, rec, logits.float().clone())
    P('   %-5s @384 %.4f | 召回 %s | 均值 %+.3f' % (mode, ppl, ' '.join('%+.3f' % rec[g_] for g_ in GAPS), sum(rec.values()) / 5))
dlog = (res['eager'][2] - res['fast'][2]).abs()
P('   差别：@384 %+.3f%% | 召回均值 %+.4f（最大的单 gap 差 %+.4f）| logits 最大差 %.3e（|logit| 最大 %.2f；逐位相同的比例 %.3f%%）' % (
    (res['fast'][0] / res['eager'][0] - 1) * 100, (sum(res['fast'][1].values()) - sum(res['eager'][1].values())) / 5,
    max(abs(res['fast'][1][g_] - res['eager'][1][g_]) for g_ in GAPS), dlog.max().item(), res['eager'][2].abs().max().item(),
    (dlog == 0).float().mean().item() * 100))
c2 = abs(res['fast'][0] / res['eager'][0] - 1) < 5e-3 and abs(sum(res['fast'][1].values()) - sum(res['eager'][1].values())) / 5 < 0.02
ok &= c2
P('   → 判据（@384 相对差 < 0.5%%、召回均值差 < 0.02）%s' % ('PASS' if c2 else 'FAIL'))
del m, res
torch.cuda.empty_cache()
del stream
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 3) 一步训练
P('')
P('== 3. 从初始化（种子 2024）走一步训练（bs32 × 384，autocast bf16，融合 AdamW）；eager、融合、eager 的等价改写各跑两次、交替进行 ==')
torch.manual_seed(2024)
m = build('gdnm3').to(DEV)
m.train()
X = torch.randint(1, G.VOC, (32, 384), device=DEV)
Y = torch.randint(1, G.VOC, (32, 384), device=DEV)


def one_step(mode):
    use(mode)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    opt.zero_grad(set_to_none=True)
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    vec = torch.cat([g.flatten() for g in grads.values()])
    opt.zero_grad(set_to_none=True)
    return loss.item(), gn.item(), vec, grads


def rdiff(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


runs = {'eager': [], 'fast': [], 'alt': []}
for mode in ('eager', 'fast', 'alt', 'eager', 'fast', 'alt'):
    runs[mode].append(one_step(mode))
e1, e2 = runs['eager']
f1, f2 = runs['fast']
a1, a2 = runs['alt']
P('   loss：eager %.6f / %.6f，融合 %.6f / %.6f，eager 改写 %.6f / %.6f | 梯度范数：eager %.6f / %.6f，融合 %.6f / %.6f，改写 %.6f / %.6f' % (
    e1[0], e2[0], f1[0], f2[0], a1[0], a2[0], e1[1], e2[1], f1[1], f2[1], a1[1], a2[1]))
# a run-to-run difference within one implementation is the noise floor; the rewritten eager sets the scale of what a
# rounding-level change does to the whole-model gradient, and the fused path is judged against that scale
noise = ' '.join('%s %.2e' % (k, rdiff(v[0][2], v[1][2])) for k, v in runs.items())
d_ef, d_ea = rdiff(e1[2], f1[2]), rdiff(e1[2], a1[2])
P('   梯度向量的相对差：同一种实现两次运行之间（噪声底）%s；eager 对 融合 %.2e；eager 对 它的等价改写 %.2e；融合 对 改写 %.2e' % (
    noise, d_ef, d_ea, rdiff(f1[2], a1[2])))

# the key gradient on the real inputs of one layer, against the same eager chain evaluated in float64
cap, orig_fwd = {}, G.MemHeads.forward


def cap_fwd(self, x, ids):
    B, S, _ = x.shape
    H, K, D = self.heads, self.kv_dim, self.id_dim
    cap['c'] = self.c_proj(self._codebook(ids)).view(B, S, H, D).detach().clone()
    cap['kx'] = self.k_extra(x).view(B, S, H, K - D).detach().clone()
    k = self.keys(x, ids)
    if torch.is_autocast_enabled():
        k = k.to(torch.get_autocast_dtype('cuda'))
    k.register_hook(lambda gr: cap.setdefault('g', gr.detach().clone()))    # the first hook to fire belongs to the last layer
    k_shift = torch.cat([k[:, :1], k[:, :-1]], dim=1)
    o, _ = G.chunk_gated_delta_rule(q=k, k=k_shift, v=k, g=x.new_zeros((B, S, H), dtype=torch.float32),
                                    beta=torch.ones((B, S, H), dtype=torch.float32, device=x.device),
                                    initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
    out = torch.einsum('bshd,hde->bshe', o, self.W_out.to(o.dtype))
    r = out.float()
    r = r * r.pow(2).mean(dim=2, keepdim=True).add(1e-6).rsqrt()
    return self.out_proj((r.to(o.dtype) * self.gate.to(o.dtype).view(1, 1, 1, -1)).reshape(B, S, H * D))


use('eager')
G.MemHeads.forward = cap_fwd
m.zero_grad(set_to_none=True)
with AC:
    loss, _ = m.forward_loss(X, Y, fused_ce=True)
loss.backward()
G.MemHeads.forward = orig_fwd
acc = {}
for name, fn in (('eager', lambda c, kx: eager(c, kx, 0.5).to(torch.bfloat16).float()),
                 ('fast', lambda c, kx: keys_fast(c, kx, 0.5).float()),
                 ('fp64', lambda c, kx: eager64(c, kx, 0.5).float())):
    c = cap['c'].double().requires_grad_(True) if name == 'fp64' else cap['c'].clone().requires_grad_(True)
    kx = cap['kx'].double().requires_grad_(True) if name == 'fp64' else cap['kx'].clone().requires_grad_(True)
    (fn(c, kx) * cap['g'].float()).sum().backward()
    acc[name] = (c.grad.clone(), kx.grad.clone())
err = {nm: (rdiff(acc[nm][0].float(), acc['fp64'][0].float()), rdiff(acc[nm][1].float(), acc['fp64'][1].float())) for nm in ('eager', 'fast')}
P('   用抓到的真实输入单独算键的梯度，对 float64 真值的相对误差（dc / dkx）：eager %.2e / %.2e，融合 %.2e / %.2e' % (
    err['eager'] + err['fast']))
old = abs(e1[0] - f1[0]) < 2e-3 and d_ef < 2e-3
P('   原判据（loss 差 < 2e-3、梯度相对差 < 2e-3）%s。这条在这里测不了：MEM 头的 delta 规则输出是大量正负项相消的和，键只差 1 个末位'
  '就被放大到 1e-3 量级（diag_gdn_mem_fast3.out），eager 自己换一种等价写法整模型的梯度就差 %.2e' % ('PASS' if old else 'FAIL', d_ea))
c3 = abs(e1[0] - f1[0]) < 2e-3 and d_ef <= 1.5 * d_ea and max(err['fast']) <= max(err['eager'])
ok &= c3
P('   → 现行判据（loss 差 < 2e-3；融合对 eager 的梯度差 ≤ 1.5 × eager 等价改写对 eager 的差；真实输入上融合的梯度误差 ≤ eager 的）%s' % (
    'PASS' if c3 else 'FAIL'))
del runs, cap, acc
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 4) 计时
P('')
P('== 4. 同进程交替计时（一步 = 前向 + 反向 + 裁剪 + 融合 AdamW，bs32 × 384）；四轮，每轮 8 步预热 + 30 步计时；报四轮最小值与中位数 ==')


def timed(m, opt, n_warm=8, n=30):
    for _ in range(n_warm):
        opt.zero_grad(set_to_none=True)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


m.train()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
torch.manual_seed(2024)
gdn = build('gdn').to(DEV)
gdn.train()
opt_g = torch.optim.AdamW(gdn.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
acc = {'eager': [], 'fast': [], 'gdn': []}
# the GPU is shared with the desktop session, so every mode gets four rounds and the minimum is what counts
for rnd in range(4):
    for mode in ('eager', 'fast'):
        use(mode)
        acc[mode].append(timed(m, opt))
    acc['gdn'].append(timed(gdn, opt_g))
    P('   第 %d 轮：eager %.1f ms | 融合 %.1f ms | GDN %.1f ms' % (rnd + 1, acc['eager'][-1], acc['fast'][-1], acc['gdn'][-1]))
use('eager')
e, f, g_ = (min(acc[k]) for k in ('eager', 'fast', 'gdn'))
P('   四轮最小值：gdnm3 eager %.1f ms（GDN 的 %.3f 倍）| gdnm3 融合 %.1f ms（GDN 的 %.3f 倍）| 省下 %.1f ms（%.1f%%）| GDN %.1f ms' % (
    e, e / g_, f, f / g_, e - f, (e - f) / e * 100, g_))
P('   四轮中位数：eager %.1f ms | 融合 %.1f ms | GDN %.1f ms' % tuple(sorted(acc[k])[2] for k in ('eager', 'fast', 'gdn')))
open('test_gdn_mem_fast.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
P('')
P('GDN MEM FAST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
