# -*- coding: utf-8 -*-
"""diag_gm3_mech.py — GM-3 预注册里事先写明要事后量的机制读数（只读；GPU 空闲时约 4 分钟）。口径与 diag_gm_mem.py 相同
   （bench 的口径：不开任何加速开关、autocast bf16、同一份语料；召回探针与官方 bench 的 Test B 逐字相同）。

   A. gdnm3@160k：旁路正常 / 关掉（mem_off）下的官方 @384 与召回；每层 MEM 读出 RMS 对 GDN 注意力输出 RMS；键里身份段占的能量；
      **同一个 token 在不同上下文里的键的余弦**（整条键、身份段、学习段各算一次），对照不同 token 之间的余弦。
   B. gdnm2@160k 与 dy@80k：同样的键统计作参照。"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.cuda()
val_stream = stream[-200_000:]
AC = torch.autocast('cuda', dtype=torch.bfloat16)
E = '/mnt/e/OpenASH_loom/'
GAPS = [32, 64, 128, 256, 384]


@torch.no_grad()
def per_token_ce(m, ids):
    with AC:
        logits, _ = m(ids)
    torch.cuda.synchronize()
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    torch.cuda.synchronize()
    return -lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def eval_len(m, L, n_win=512, bs=32):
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


def show(tag, ppl, rec):
    print('   %-28s @384 %.3f | 召回 gain %s | 均值 %+.3f' % (tag, ppl, ' '.join('%+.2f' % rec[g] for g in GAPS), sum(rec.values()) / len(GAPS)))


def rms(t):
    return t.float().pow(2).mean().sqrt().item()


def cos_stats(k, ids):
    """k: (N, K) 已 L2 归一化的键；ids: (N,)。返回 (同一个 token 的键两两余弦：按对加权（高频 token 占权重大）/ 按类型平均 / 只看最常见的 100 种；
       全体两两平均余弦；出现 ≥ 2 次的类型数)。同一类型内无序对的余弦之和 = (‖Σk‖² − n) / 2（单位向量）。"""
    N, K = k.shape
    uniq, inv = torch.unique(ids, return_inverse=True)
    T = uniq.numel()
    s = torch.zeros(T, K, device=k.device).index_add_(0, inv, k)
    n = torch.zeros(T, device=k.device).index_add_(0, inv, torch.ones(N, device=k.device))
    num = (s.pow(2).sum(-1) - n) / 2
    pairs = n * (n - 1) / 2
    m = n >= 2
    top = torch.argsort(n, descending=True)[:100]
    mt = m[top]
    all_s = k.sum(0)
    return ((num[m].sum() / pairs[m].sum()).item(), (num[m] / pairs[m]).mean().item(),
            (num[top][mt].sum() / pairs[top][mt].sum()).item(), ((all_s.pow(2).sum() - N) / (N * (N - 1))).item(), int(m.sum().item()))


def norm_rows(t):
    return t / (t.norm(dim=-1, keepdim=True) + 1e-6)


probe = torch.stack([val_stream[i:i + 385] for i in range(0, 200000 - 385, 25000)][:8]).cuda()
pid = probe[:, :-1].contiguous()
flat_ids = pid.reshape(-1)
print('探针：8 × 384 = %d 个位置，%d 种 token（出现 ≥ 2 次的用于同 token 余弦）' % (flat_ids.numel(), torch.unique(flat_ids).numel()))

# ---------------------------------------------------------------- A. gdnm3
print()
print('=== A. gdnm3@160k（GDN 主干 + MEM 头，键里身份段占一半能量）===')
torch.manual_seed(2024)
gm = build('gdnm3').cuda()
gm.load_state_dict(torch.load(E + 'full_gdnm3_160k/model.pt', map_location='cpu', weights_only=True), strict=True)
gm.eval()
import os                                                           # noqa: E402
if os.environ.get('SKIP_EVAL', '0') == '1':
    print('   （旁路开关的评测在第一次运行里做过，见 diag_gm3_mech_eval.out；这次只重算键的统计量）')
else:
    g_on = (eval_len(gm, 384), recall(gm))
    show('旁路正常', *g_on)
    for layer in gm.model.model.layers:
        layer.attn.mem_off = True
    g_off = (eval_len(gm, 384), recall(gm))
    show('旁路关掉（mem_off）', *g_off)
    for layer in gm.model.model.layers:
        layer.attn.mem_off = False
    print('   旁路开关的差别：@384 %.3f 对 %.3f（%+.2f%%）| 召回均值 %+.3f 对 %+.3f（%+.3f）' % (
        g_on[0], g_off[0], (g_off[0] / g_on[0] - 1) * 100, sum(g_on[1].values()) / 5, sum(g_off[1].values()) / 5,
        (sum(g_off[1].values()) - sum(g_on[1].values())) / 5))


@torch.no_grad()
def layer_keys(model, tag):
    """逐层：取归一化输入，算 MEM 头的键与两段各自的同 token 余弦。"""
    with torch.no_grad():
        stash = {}
        hooks = []
        for i, layer in enumerate(model.model.model.layers):
            def mk(i):
                def h(mod, args, kwargs, output):
                    stash[i] = kwargs['hidden_states'].detach()
                return h
            hooks.append(layer.attn.register_forward_hook(mk(i), with_kwargs=True))
        with AC:
            model(pid)
        for h in hooks:
            h.remove()
        print('   %s：层 | MEM 读出 RMS / GDN 注意力输出 RMS | 身份段占键能量 | 同 token 余弦：整条键（按对加权 / 按类型 / 最常见 100 种）| 身份段（按对）| 学习段（按对 / 最常见 100 种）| 不同 token 平均' % tag)
        for i, layer in enumerate(model.model.model.layers):
            w = layer.attn
            x = stash[i].float()
            mem = w.mem
            c = mem.c_proj(mem._codebook(pid)).view(*pid.shape, 3, 96)
            kx = mem.k_extra(x).view(*pid.shape, 3, 160)
            k = mem.keys(x, pid)
            share = c.float().pow(2).sum(-1).mean().item() / (c.float().pow(2).sum(-1).mean().item() + kx.float().pow(2).sum(-1).mean().item())
            whole = [cos_stats(k[:, :, h].reshape(-1, 256), flat_ids) for h in range(3)]
            idm = [cos_stats(norm_rows(c[:, :, h].float()).reshape(-1, 96), flat_ids) for h in range(3)]
            lrn = [cos_stats(norm_rows(kx[:, :, h].float()).reshape(-1, 160), flat_ids) for h in range(3)]
            with torch.no_grad(), AC:
                inner = w.attn(hidden_states=stash[i])[0]
                mem_out = w.mem(stash[i], pid)
            print('   %d | %.4f / %.4f = %.3f | %5.1f%% | %.3f / %.3f / %.3f | %.3f | %.3f / %.3f | %.3f' % (
                i, rms(mem_out), rms(inner), rms(mem_out) / rms(inner), share * 100,
                sum(z[0] for z in whole) / 3, sum(z[1] for z in whole) / 3, sum(z[2] for z in whole) / 3,
                sum(z[0] for z in idm) / 3, sum(z[0] for z in lrn) / 3, sum(z[2] for z in lrn) / 3, sum(z[3] for z in whole) / 3))


layer_keys(gm, 'gdnm3')
del gm
torch.cuda.empty_cache()

# ---------------------------------------------------------------- B. 参照：gdnm2、dy@80k
print()
print('=== B. 参照：gdnm2@160k（键不约束）===')
torch.manual_seed(2024)
g2 = build('gdnm2').cuda()
g2.load_state_dict(torch.load(E + 'full_gdnm2_160k/model.pt', map_location='cpu', weights_only=True), strict=True)
g2.eval()
layer_keys(g2, 'gdnm2')
del g2
torch.cuda.empty_cache()

print()
print('=== B. 参照：dy@80k（三通道；MEM 头 = 前 3 个头，身份段 = 前 96 维）===')
torch.manual_seed(2024)
dy = build('v53dy').cuda()
dy.load_state_dict(torch.load(E + 'full_v53dy_80k/model.pt', map_location='cpu', weights_only=True), strict=True)
dy.eval()
_orig = O.chunk_gated_delta_rule
REC = []


def spy(q, k, v, g, beta, **kw):
    if torch.is_autocast_enabled():
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o, s = _orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
    if q.shape[2] == 8:
        REC.append(k.detach())
        del REC[:-8]
    return o, s


O.chunk_gated_delta_rule = spy
with torch.no_grad(), AC:
    dy(pid)
rec = REC[-len(dy.decoder_layers):]
# dy 的 MEM 头是「键前移一位」写入的：送进 FLA 的 k 在位置 t 是 token t−1 的键（首位置是自己的键）。
#   第一版直接拿位置 t 的 token 去对，错了一格（第 0 层的同 token 余弦因此只有 0.028）。这里用前一个 token 对齐。
flat_prev = torch.cat([pid[:, :1], pid[:, :-1]], dim=1).reshape(-1)
print('   dy：层 | 同 token 余弦：整条键（按对加权 / 按类型 / 最常见 100 种）| 前 96 维（按对）| 后 160 维（按对 / 最常见 100 种）| 不同 token 平均 | 前 96 维占键能量')
for i, k_ in enumerate(rec):
    kk = norm_rows(k_[:, :, :3].float())
    whole = [cos_stats(kk[:, :, h].reshape(-1, 256), flat_prev) for h in range(3)]
    idm = [cos_stats(norm_rows(k_[:, :, h, :96].float()).reshape(-1, 96), flat_prev) for h in range(3)]
    lrn = [cos_stats(norm_rows(k_[:, :, h, 96:].float()).reshape(-1, 160), flat_prev) for h in range(3)]
    share = k_[:, :, :3, :96].float().pow(2).sum(-1).mean().item() / k_[:, :, :3].float().pow(2).sum(-1).mean().item()
    print('   %d | %.3f / %.3f / %.3f | %.3f | %.3f / %.3f | %.3f | %5.1f%%' % (
        i, sum(z[0] for z in whole) / 3, sum(z[1] for z in whole) / 3, sum(z[2] for z in whole) / 3, sum(z[0] for z in idm) / 3,
        sum(z[0] for z in lrn) / 3, sum(z[2] for z in lrn) / 3, sum(z[3] for z in whole) / 3, share * 100))
O.chunk_gated_delta_rule = _orig
print('DIAG GM3 MECH DONE')
