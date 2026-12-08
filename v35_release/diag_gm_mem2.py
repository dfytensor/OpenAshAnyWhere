# -*- coding: utf-8 -*-
"""diag_gm_mem2.py — diag_gm_mem.py 的 B 部分扩到 dy@80k 与 dmn@80k（都没有 ① 通道，召回都保住了）：
   MEM 头的输出置零后 @384 与召回怎么变；MEM 键里身份段的能量比例；MEM 头读出对 WRITE 头读出的 RMS 比值。
   口径同 diag_gm_mem.py（不开加速开关；召回探针与官方 bench 的 Test B 逐字相同）。"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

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
        lo, hi = PREFIX + A_SPAN + gap - 1, PREFIX + 2 * A_SPAN + gap - 1
        ce_r_sum = ce_f_sum = 0.0
        n = 0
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


def rms(t):
    return t.float().pow(2).mean().sqrt().item()


probe = torch.stack([val_stream[i:i + 385] for i in range(0, 200000 - 385, 25000)][:8]).cuda()
pid = probe[:, :-1].contiguous()
_orig = O.chunk_gated_delta_rule
STATE = {'zero': False}
REC = []


def spy(q, k, v, g, beta, **kw):
    if torch.is_autocast_enabled():
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o, s = _orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
    if q.shape[2] == 8:
        REC.append((k.detach(), o.detach()))
        del REC[:-8]
        if STATE['zero']:
            o = torch.cat([torch.zeros_like(o[:, :, :3]), o[:, :, 3:]], dim=2)
    return o, s


O.chunk_gated_delta_rule = spy
for arch, key in (('v53dy', 'full_v53dy_80k'), ('v53dmn', 'full_v53dmn_80k')):
    torch.manual_seed(2024)
    m = build(arch).to(DEV)
    m.load_state_dict(torch.load(E + key + '/model.pt', map_location='cpu', weights_only=True), strict=True)
    m.eval()
    STATE['zero'] = False
    r0, p0 = recall(m), eval_len(m)
    STATE['zero'] = True
    r1, p1 = recall(m), eval_len(m)
    STATE['zero'] = False
    print('=== %s@80k ===' % arch)
    print('   正常            @384 %.3f | 召回 %s | 均值 %+.3f' % (p0, ' '.join('%+.2f' % r0[g] for g in GAPS), sum(r0.values()) / 5))
    print('   MEM 头输出置零  @384 %.3f | 召回 %s | 均值 %+.3f' % (p1, ' '.join('%+.2f' % r1[g] for g in GAPS), sum(r1.values()) / 5))
    with torch.no_grad(), AC:
        m(pid)
    rec = REC[-len(m.decoder_layers):]                  # 记录里只留最近 8 次调用：取最后「层数」个才是这一次前向的各层
    for i, lay in enumerate(m.decoder_layers):
        a = lay.self_attention_linear
        k_, o_ = rec[i]
        W = a.W_out_state
        mo = torch.einsum('bshd,hde->bshe', o_[:, :, :3].float(), W[:3].float())
        wo = torch.einsum('bshd,hde->bshe', o_[:, :, 3:].float(), W[3:].float())
        D = a.d_head
        sm = k_[:, :, :3, :D].float().pow(2).sum(-1).mean().item() / k_[:, :, :3].float().pow(2).sum(-1).mean().item()
        sw = k_[:, :, 3:, :D].float().pow(2).sum(-1).mean().item() / k_[:, :, 3:].float().pow(2).sum(-1).mean().item()
        print('   第 %d 层：MEM 读出 RMS %.4f | WRITE 读出 RMS %.4f | 比值 %.3f | MEM 键里身份段占能量 %.1f%% | WRITE 键 %.1f%%' % (
            i, rms(mo), rms(wo), rms(mo) / rms(wo), sm * 100, sw * 100))
    del m
    torch.cuda.empty_cache()
print('DIAG GM MEM2 DONE')
