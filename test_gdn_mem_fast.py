# -*- coding: utf-8 -*-
"""test_gdn_mem_fast.py — gdn_mem_fast.py（MEM 头键构成的融合实现）在 GPU 上的验收。GPU 空闲时约 5 分钟。输出 test_gdn_mem_fast.out。
   1) kernel 级：真实形状（36,864 行 × 96 / 160）下对 eager——fp32 的相对误差；bf16 下逐位相同的比例、落在 1 个末位内的比例（前向与梯度）。
   2) 旧权重回归：gdnm3@160k（GM-3 的最终权重）在官方口径下（autocast bf16、不开加速开关、同一份语料）eager 对融合版：
      @384、召回 gain（与官方 bench 的 Test B 逐字相同的探针）、logits 的最大差。
   3) 从初始化（种子 2024）走一步训练：loss 与梯度范数 eager 对融合版。
   4) 同进程交替计时（ABAB）：gdnm3 的 eager / 融合版一步训练，以及 GDN 公平配方（arch gdn）作参照。"""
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


def relerr(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def within_one_ulp_bf16(a_bf16, ref):
    ulp = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(1e-30))) - 7)
    return ((a_bf16.float() - ref).abs() <= 1.01 * ulp + 1e-30).float().mean().item()


EAGER_KEYS = G.MemHeads.keys


def use(mode):
    G.MemHeads.keys = EAGER_KEYS if mode == 'eager' else FAST_KEYS


FAST_KEYS = None
enable_fast_keys()
FAST_KEYS = G.MemHeads.keys
assert FAST_KEYS is not EAGER_KEYS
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
    e32 = relerr(kf.float(), ref)
    same_f = (kf == ref.to(dtype)).float().mean().item()
    w_f = within_one_ulp_bf16(kf, ref)
    same_g = min((c2.grad == gc.grad.to(dtype)).float().mean().item(), (kx2.grad == gk.grad.to(dtype)).float().mean().item())
    w_g = min(within_one_ulp_bf16(c2.grad, gc.grad), within_one_ulp_bf16(kx2.grad, gk.grad))
    good = e32 < 1e-5 and w_f == 1.0 and w_g == 1.0
    ok &= good
    P('   %-15s 对 eager：rel.err %.2e | 与「eager 转 bf16」逐位相同：前向 %.4f%% 梯度 %.4f%% | 落在 1 个末位内：前向 %.2f%% 梯度 %.2f%% → %s' % (
        str(dtype), e32, same_f * 100, same_g * 100, w_f * 100, w_g * 100, 'PASS' if good else 'FAIL'))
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
P('   → 判据（@384 相对差 < 0.5%、召回均值差 < 0.02）%s' % ('PASS' if c2 else 'FAIL'))
del m, res
torch.cuda.empty_cache()
del stream
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 3) 一步训练
P('')
P('== 3. 从初始化（种子 2024）走一步训练（bs32 × 384，autocast bf16，融合 AdamW）==')
torch.manual_seed(2024)
m = build('gdnm3').to(DEV)
m.train()
X = torch.randint(1, G.VOC, (32, 384), device=DEV)
Y = torch.randint(1, G.VOC, (32, 384), device=DEV)
out = {}
for mode in ('eager', 'fast'):
    use(mode)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    opt.zero_grad(set_to_none=True)
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    vec = torch.cat([p.grad.detach().flatten() for p in m.parameters() if p.grad is not None])
    out[mode] = (loss.item(), gn.item(), vec)
    opt.zero_grad(set_to_none=True)
d = (out['eager'][2] - out['fast'][2]).norm() / out['eager'][2].norm()
P('   loss %.6f 对 %.6f | 梯度范数 %.6f 对 %.6f | 梯度向量的相对差 %.2e' % (out['eager'][0], out['fast'][0], out['eager'][1], out['fast'][1], d.item()))
c3 = abs(out['eager'][0] - out['fast'][0]) < 2e-3 and d.item() < 2e-3
ok &= c3
P('   → 判据（loss 差 < 2e-3、梯度相对差 < 2e-3）%s' % ('PASS' if c3 else 'FAIL'))
del out, vec
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 4) 计时
P('')
P('== 4. 同进程交替计时（一步 = 前向 + 反向 + 裁剪 + 融合 AdamW，bs32 × 384）；两轮，每轮 8 步预热 + 30 步计时 ==')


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
for rnd in range(2):
    for mode in ('eager', 'fast'):
        use(mode)
        acc[mode].append(timed(m, opt))
    acc['gdn'].append(timed(gdn, opt_g))
    P('   第 %d 轮：eager %.1f ms | 融合 %.1f ms | GDN %.1f ms' % (rnd + 1, acc['eager'][-1], acc['fast'][-1], acc['gdn'][-1]))
use('eager')
e, f, g_ = sum(acc['eager']) / 2, sum(acc['fast']) / 2, sum(acc['gdn']) / 2
P('   均值：gdnm3 eager %.1f ms（GDN 的 %.3f 倍）| gdnm3 融合 %.1f ms（GDN 的 %.3f 倍）| 省下 %.1f ms（%.1f%%）| GDN %.1f ms' % (
    e, e / g_, f, f / g_, e - f, (e - f) / e * 100, g_))
open('test_gdn_mem_fast.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
P('')
P('GDN MEM FAST %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
