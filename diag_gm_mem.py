# -*- coding: utf-8 -*-
"""diag_gm_mem.py — GM-1 判读后的核对（只读；GPU 空闲时约 4 分钟）。bench 的口径：不开任何加速开关、autocast bf16、同一份语料。

GM-1：gm（GDN 主干 + MEM 头旁路）的 LM 与 GDN 持平，召回没有领先。这里回答两个问题：
  A. gm 里的 MEM 头到底有没有被用起来？
     - 每层 MEM 读出的 RMS 对 GDN 注意力输出 RMS 的比值；W_out / out_proj / c_proj 相对初始化漂移了多少；
       键里身份段（码本的前 96 维）占的能量比例；
     - 推理时把旁路整个关掉，官方 @384 与召回变不变。
  B. 同样的量在 dmk@160k（召回领先的那个模型）里是多少？
     - MEM 头（前 3 个头）的读出 RMS 对 WRITE 头（后 5 个头）的比值；MEM 键里身份段的能量比例；
     - 推理时把 MEM 头的 FLA 输出置零，官方 @384 与召回变不变（模型不是这样训的，LM 会掉；看的是召回塌不塌）。
召回探针与官方 bench 的 Test B 逐字相同（A_SPAN=24、PREFIX=64、BS=16、NBATCH=6、生成器种子 99）。"""
import math
import os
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
DATA = '/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt'
stream = load_stream(DATA)
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.cuda()
val_stream = stream[-200_000:]
del DATA
AC = torch.autocast('cuda', dtype=torch.bfloat16)
E = '/mnt/e/OpenASH_loom/'


@torch.no_grad()
def per_token_ce(m, ids):
    with AC:
        logits, _ = m(ids)
    torch.cuda.synchronize()            # WSL 下的怪癖：不在每步后同步，偶发的异步错误会浮到后面某个分配点上（报「device not ready」）
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    torch.cuda.synchronize()
    return -lp.gather(-1, tgt := ids[:, 1:].unsqueeze(-1)).squeeze(-1)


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


A_SPAN, PREFIX, GAPS, BS, NBATCH = 24, 64, [32, 64, 128, 256, 384], 16, 6


@torch.no_grad()
def recall(m):
    out = {}
    for gap in GAPS:
        gen = torch.Generator(device='cpu').manual_seed(99)
        seq_len = PREFIX + A_SPAN + gap + A_SPAN
        ce_r_sum = ce_f_sum = 0.0
        n = 0
        lo = PREFIX + A_SPAN + gap - 1
        hi = PREFIX + 2 * A_SPAN + gap - 1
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
            ce_r_sum += per_token_ce(m, torch.stack(rep)).cuda()[:, lo:hi].sum().item()
            ce_f_sum += per_token_ce(m, torch.stack(fre)).cuda()[:, lo:hi].sum().item()
            n += BS * (hi - lo)
        out[gap] = ce_f_sum / n - ce_r_sum / n
    return out


def show(tag, ppl, rec):
    print('   %-34s @384 %.3f | 召回 gain %s | 均值 %+.3f' % (tag, ppl, ' '.join('%+.2f' % rec[g] for g in GAPS), sum(rec.values()) / len(GAPS)))


def rms(t):
    return t.float().pow(2).mean().sqrt().item()


probe = torch.stack([val_stream[i:i + 385] for i in range(0, 200000 - 385, 25000)][:8]).cuda()
pid = probe[:, :-1].contiguous()
VA = os.environ.get('GM_VARIANT', 'gdnm')                  # gdnm = gm（GM-1）；gdnm2 = GM-2
DO_B = os.environ.get('GM_SKIP_B', '0') != '1'

print('=== A. %s（GDN 主干 + MEM 头）@160k ===' % VA)
torch.manual_seed(2024)
gm = build(VA).cuda()
gm.load_state_dict(torch.load(E + 'full_%s_160k/model.pt' % VA, map_location='cpu', weights_only=True), strict=True)
gm.eval()
g_on = (eval_len(gm, 384), recall(gm))
show('旁路正常', *g_on)
for layer in gm.model.model.layers:
    layer.attn.mem_off = True
g_off = (eval_len(gm, 384), recall(gm))
show('旁路关掉（mem_off）', *g_off)
for layer in gm.model.model.layers:
    layer.attn.mem_off = False
with torch.no_grad(), AC:
    # 逐层取归一化输入与注意力总输出：重放一遍前向，钩住每层 GDNWithMem 的输入
    stash = {}
    hooks = []
    for i, layer in enumerate(gm.model.model.layers):
        def mk(i):
            def h(mod, args, kwargs, output):
                stash[i] = (kwargs['hidden_states'].detach(), output[0].detach())
            return h
        hooks.append(layer.attn.register_forward_hook(mk(i), with_kwargs=True))
    gm(pid)
    for h in hooks:
        h.remove()
    for i, layer in enumerate(gm.model.model.layers):
        w = layer.attn
        x, total = stash[i]
        ids = pid
        with AC:
            inner = w.attn(hidden_states=x)[0]
            mem_out = w.mem(x, ids)
            c = w.mem.c_proj(w.mem._codebook(ids)).view(*ids.shape, 3, 96)
            kx = w.mem.k_extra(x).view(*ids.shape, 3, 160)
        share = c.float().pow(2).sum(-1).mean().item() / (c.float().pow(2).sum(-1).mean().item() + kx.float().pow(2).sum(-1).mean().item())
        n = w.mem.W_out.numel()
        w_ratio = w.mem.W_out.float().norm().item() / (0.02 * math.sqrt(n))
        w0 = torch.zeros_like(w.mem.out_proj.weight)
        w0[:288] = torch.eye(288, device=w0.device)
        dev = (w.mem.out_proj.weight - w0).norm().item() / w0.norm().item()
        print('   第 %d 层：MEM 读出 RMS %.4f | GDN 注意力输出 RMS %.4f | 比值 %.4f | 键里身份段占能量 %.1f%% | W_out 是初值的 %.2f 倍 | out_proj 偏离恒等 %.2f | c_proj 是初值的 %.2f 倍' % (
            i, rms(mem_out), rms(inner), rms(mem_out) / rms(inner), share * 100, w_ratio, dev,
            w.mem.c_proj.weight.float().norm().item() / (64 ** -0.5 * w.mem.c_proj.weight.numel() ** 0.5)))
print('   旁路开关的差别：@384 %.3f 对 %.3f（%+.2f%%）| 召回均值 %+.3f 对 %+.3f' % (g_on[0], g_off[0], (g_off[0] / g_on[0] - 1) * 100, sum(g_on[1].values()) / 5, sum(g_off[1].values()) / 5))
del gm
torch.cuda.empty_cache()

if not DO_B:
    print('DIAG GM MEM DONE')
    sys.exit(0)

print()
print('=== B. dmk@160k（三通道，MEM 头移位写入）作对照 ===')
torch.manual_seed(2024)
dm = build('v53dmk').cuda()
dm.load_state_dict(torch.load(E + 'full_v53dmk_160k/model.pt', map_location='cpu', weights_only=True), strict=True)
dm.eval()
d_on = (eval_len(dm, 384), recall(dm))
show('正常', *d_on)
_orig = O.chunk_gated_delta_rule
STATE = {'zero': False}
REC = []


def spy(q, k, v, g, beta, **kw):
    # 原函数带着 FLA 自己的装饰器：input_guard 把输入变成连续的，autocast_custom_fwd 在 autocast 下把 q / k / v 转成 bf16
    # （fp32 进 kernel 会触发它的非法访存——open_ash_v3 里 v4.7 的注释早写过；转置视图不拷连续同样越界）。
    # 第一版替换函数两样都没做，前两轮就是死在这里的。
    if torch.is_autocast_enabled():
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o, s = _orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
    if q.shape[2] == 8:
        REC.append((k.detach(), o.detach()))
        del REC[:-8]                  # 只留最近几次调用的记录（统计那一次前向的 7 层在最后）
        if STATE['zero']:
            o = torch.cat([torch.zeros_like(o[:, :, :3]), o[:, :, 3:]], dim=2)
    return o, s


O.chunk_gated_delta_rule = spy
STATE['zero'] = True
d_zero = (eval_len(dm, 384), recall(dm))
show('推理时 MEM 头的输出置零', *d_zero)
STATE['zero'] = False
with torch.no_grad(), AC:
    dm(pid)
rec = REC[-len(dm.decoder_layers):]                      # 记录里只留最近 8 次调用：取最后 7 个才是这一次前向的各层（第一版按 REC[i] 取，层号错了一位）
for i, a in enumerate(dm.decoder_layers):
    k_, o_ = rec[i]
    W = a.self_attention_linear.W_out_state
    mem_out = torch.einsum('bshd,hde->bshe', o_[:, :, :3].float(), W[:3].float())
    wr_out = torch.einsum('bshd,hde->bshe', o_[:, :, 3:].float(), W[3:].float())
    share = k_[:, :, :3, :96].float().pow(2).sum(-1).mean().item() / k_[:, :, :3].float().pow(2).sum(-1).mean().item()
    share_w = k_[:, :, 3:, :96].float().pow(2).sum(-1).mean().item() / k_[:, :, 3:].float().pow(2).sum(-1).mean().item()
    print('   第 %d 层：MEM 头读出 RMS %.4f | WRITE 头读出 RMS %.4f | 比值 %.3f | MEM 键里身份段占能量 %.1f%% | WRITE 键里身份段占能量 %.1f%%' % (
        i, rms(mem_out), rms(wr_out), rms(mem_out) / rms(wr_out), share * 100, share_w * 100))
O.chunk_gated_delta_rule = _orig
print('   置零的差别：@384 %.3f 对 %.3f（%+.2f%%）| 召回均值 %+.3f 对 %+.3f' % (d_on[0], d_zero[0], (d_zero[0] / d_on[0] - 1) * 100, sum(d_on[1].values()) / 5, sum(d_zero[1].values()) / 5))
print('DIAG GM MEM DONE')
