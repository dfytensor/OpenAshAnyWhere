# -*- coding: utf-8 -*-
"""diag_gm_share.py — 推理时改 MEM 键里身份段的能量占比，看 GM-3 / GM-3R 的 @384 ppl 与召回 gain 怎么变（不训练，只读权重；GPU 空闲时约 6 分钟）。
    动机：GM-3 的键里身份段占 50%，同一个 token 在不同上下文里的键的余弦是 1.00 / 0.58 / 0.56 / 0.58 / 0.72（第 0–4 层）；
    MEM 头是不衰减、β = 1 的 delta 规则，同 token 的键每在别的上下文里出现一次，就按余弦比例覆盖掉之前的表项。
    dy 的对应读数是 1.00 / 0.93 / 0.59 / 0.08 / 0.14（深层几乎上下文专属），长距离 gap 的召回领先更大（256 / 384：+0.32 / +0.39，
    GM-3 是 +0.05 / +0.17）。假说：0.5 偏高。这里在训练好的权重上推理时把占比换成别的值——键的分布变了，读出并没有适应，
    所以只是一条粗测的响应曲线：如果低占比在推理时就能提高召回，值得训一条低占比的 GM-4；如果只会变差，不能说明训练后也差。
输出 diag_gm_share.out。"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                          # noqa: E402
import baseline_gdn_mem as G                                        # noqa: E402

DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
E = '/mnt/e/OpenASH_loom/'
GAPS = [32, 64, 128, 256, 384]
SHARES = [0.5, 0.35, 0.25, 0.15, 0.1, 1.0, 0.0]
CKS = [('gm3', 'full_gdnm3_160k'), ('gm3r', 'full_gdnm3_s2_160k')]
GDN_GAIN = {32: 1.37, 64: 1.38, 128: 0.71, 256: 0.42, 384: -0.02}
lines = []


def P(s=''):
    print(s, flush=True)
    lines.append(s)


def keys_with_share(share):
    def keys(self, x, ids):
        B, S, _ = x.shape
        H, K, D = self.heads, self.kv_dim, self.id_dim
        a = math.sqrt(share)
        c = self.c_proj(self._codebook(ids)).view(B, S, H, D)
        kx = self.k_extra(x).view(B, S, H, K - D)
        cf = c.float() / (c.float().norm(dim=-1, keepdim=True) + 1e-6) * a
        kf = kx.float() / (kx.float().norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(1.0 - share)
        k = torch.cat([cf, kf], dim=-1)
        return k / (k.norm(dim=-1, keepdim=True) + 1e-6)
    return keys


stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.cuda()
val_stream = stream[-200_000:]


@torch.no_grad()
def per_token_ce(m, ids):
    with AC:
        logits, _ = m(ids)
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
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
        tot += loss.item() * L * win.shape[0]
        cnt += L * win.shape[0]
    return math.exp(tot / cnt)


@torch.no_grad()
def recall(m):
    """与官方 bench 的 Test B 逐字相同的探针。返回各 gap 的 (gain, repeat CE, fresh CE)。"""
    A_SPAN, PREFIX, BS, NBATCH = 24, 64, 16, 6
    gain, ce_r, ce_f = {}, {}, {}
    for gap in GAPS:
        gen = torch.Generator(device='cpu').manual_seed(99)
        seq_len = PREFIX + A_SPAN + gap + A_SPAN
        r_sum = f_sum = 0.0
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
            r_sum += per_token_ce(m, torch.stack(rep))[:, lo:hi].sum().item()
            f_sum += per_token_ce(m, torch.stack(fre))[:, lo:hi].sum().item()
            n += BS * (hi - lo)
        gain[gap], ce_r[gap], ce_f[gap] = f_sum / n - r_sum / n, r_sum / n, f_sum / n
    return gain, ce_r, ce_f


@torch.no_grad()
def same_token_cos(m, ids):
    """同一个 token 在不同上下文里的键的余弦（按对加权），逐层。ids: (1, S) 的 token 序列；只算出现 2–6 次的 token。"""
    keys_all, hooks = [], []

    def hook(mod, args, kwargs, output):
        keys_all.append(mod.keys(args[0], args[1]).float())

    for layer in m.model.model.layers:            # build() 给的是包装类：wrapper.model 是 ForCausalLM，再往下才是模型与各层
        hooks.append(layer.attn.mem.register_forward_hook(hook, with_kwargs=True))
    with AC:
        m(ids)
    for h in hooks:
        h.remove()
    tid = ids[0]
    same = tid[None, :] == tid[:, None]
    cnt = same.sum(1)
    upper = torch.triu(torch.ones_like(same, dtype=torch.bool), diagonal=1)
    ok_pair = same & upper & (cnt[:, None] >= 2) & (cnt[:, None] <= 6)
    den = ok_pair.sum().clamp_min(1).item()
    out = []
    for k in keys_all:                                   # (1, S, H, K)
        k = k[0] / (k[0].norm(dim=-1, keepdim=True) + 1e-6)
        cs = [((k[:, h] @ k[:, h].t()) * ok_pair).sum().item() / den for h in range(k.shape[1])]
        out.append(sum(cs) / len(cs))
    return out


probe_ids = val_stream[:1024].view(1, -1)
for tag, ck in CKS:
    torch.manual_seed(2024)
    m = build('gdnm3').to(DEV)
    m.load_state_dict(torch.load(E + ck + '/model.pt', map_location='cpu', weights_only=True), strict=True)
    m.eval()
    P('')
    P('== %s（%s）：推理时改身份段占比 ==（参照：GDN 公平配方的召回 gain %s，均值 %+.3f）' % (
        tag, ck, ' '.join('%+.2f' % GDN_GAIN[g_] for g_ in GAPS), sum(GDN_GAIN.values()) / 5))
    for share in SHARES:
        G.MemHeads.keys = keys_with_share(share)
        gain, ce_r, ce_f = recall(m)
        ppl = eval_len(m)
        cos = same_token_cos(m, probe_ids)
        d = [gain[g_] - GDN_GAIN[g_] for g_ in GAPS]
        P('   占比 %.2f | @384 %.4f | 召回 gain %s | 均值 %+.3f（对 GDN %+.3f，领先 %d/5）| repeat CE %s | 同 token 键余弦 %s' % (
            share, ppl, ' '.join('%+.3f' % gain[g_] for g_ in GAPS), sum(gain.values()) / 5, sum(d) / 5,
            sum(1 for v in d if v > 0), ' '.join('%.3f' % ce_r[g_] for g_ in GAPS), ' / '.join('%.2f' % c for c in cos)))
    del m
    torch.cuda.empty_cache()
open('diag_gm_share.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
