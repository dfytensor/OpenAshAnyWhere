# -*- coding: utf-8 -*-
"""diag_gm_cos.py — 同一个 token 在不同上下文里的 MEM 键余弦：把两种统计口径放到同一组探针、同一份实现下量清楚（只读权重；GPU 空闲时约 2 分钟）。
    背景：diag_gm3_mech.py 报的 GM-3 是 1.00 / 0.58 / 0.56 / 0.58 / 0.72（全部 token 按对加权，探针 8 × 384），
    diag_gm_share.py 报的是 1.00 / 0.97 / 0.92 / 0.86 / 0.85（只算出现 2–6 次的 token，探针 1 × 1024）。这里两种口径 × 两种探针一起量，
    并给 dy@80k、dyR@80k 同口径的数（它们的 MEM 头 = 送进 FLA 的前 3 个头；写入键前移一位，所以用前一个 token 对齐）。
    讨论表项互相覆盖时，「全部 token 按对加权」才是对应的口径——模型实际遇到的每一对同 token 键都会发生覆盖。
输出 diag_gm_cos.out。"""
import math
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                          # noqa: E402
import baseline_gdn_mem as G                                        # noqa: E402
import open_ash_v3 as O                                             # noqa: E402

torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
E = '/mnt/e/OpenASH_loom/'
lines = []


def P(s=''):
    print(s, flush=True)
    lines.append(s)


stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.cuda()
val_stream = stream[-200_000:]
PROBES = [('8×384', torch.stack([val_stream[i:i + 385] for i in range(0, 200000 - 385, 25000)][:8])[:, :-1].contiguous()),
          ('1×1024', val_stream[:1024].view(1, -1).contiguous())]


def norm_rows(t):
    return t / (t.norm(dim=-1, keepdim=True) + 1e-6)


def cos_pair_weighted(k, ids):
    """同一个 token 的键两两余弦，按对加权（diag_gm3_mech.py 的口径）：同一类型内无序对的余弦之和 = (‖Σk‖² − n) / 2。"""
    N, K = k.shape
    uniq, inv = torch.unique(ids, return_inverse=True)
    T = uniq.numel()
    s = torch.zeros(T, K, device=k.device).index_add_(0, inv, k)
    n = torch.zeros(T, device=k.device).index_add_(0, inv, torch.ones(N, device=k.device))
    num = (s.pow(2).sum(-1) - n) / 2
    pairs = n * (n - 1) / 2
    m = n >= 2
    return (num[m].sum() / pairs[m].sum()).item()


def cos_restricted(k, ids):
    """只算出现 2–6 次的 token（diag_gm_share.py 的口径）。"""
    N, K = k.shape
    uniq, inv = torch.unique(ids, return_inverse=True)
    T = uniq.numel()
    s = torch.zeros(T, K, device=k.device).index_add_(0, inv, k)
    n = torch.zeros(T, device=k.device).index_add_(0, inv, torch.ones(N, device=k.device))
    num = (s.pow(2).sum(-1) - n) / 2
    pairs = n * (n - 1) / 2
    m = (n >= 2) & (n <= 6)
    return (num[m].sum() / pairs[m].sum()).item() if m.any() else float('nan')


def layer_stats(keys, ids):
    """keys: 逐层的键 (B, S, H, K)。返回逐层 (按对加权, 只算 2–6 次)，对头取平均。"""
    out = []
    for k in keys:
        k = norm_rows(k.float())
        a = [cos_pair_weighted(k[:, :, h].reshape(-1, k.shape[-1]), ids) for h in range(k.shape[2])]
        b = [cos_restricted(k[:, :, h].reshape(-1, k.shape[-1]), ids) for h in range(k.shape[2])]
        out.append((sum(a) / len(a), sum(b) / len(b)))
    return out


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


@torch.no_grad()
def gm_keys(m, pid):
    keys_all, hooks = [], []

    def hook(mod, args, kwargs, output):
        keys_all.append(mod.keys(args[0], args[1]).float())

    for layer in m.model.model.layers:
        hooks.append(layer.attn.mem.register_forward_hook(hook, with_kwargs=True))
    with AC:
        m(pid)
    for h in hooks:
        h.remove()
    return keys_all


_orig_fla = O.chunk_gated_delta_rule


@torch.no_grad()
def dy_keys(m, pid):
    """dy：截获主记忆那次 FLA 调用（8 个头）送进去的 k；前 3 个头是 MEM 头。"""
    rec = []

    def spy(q, k, v, g, beta, **kw):
        if torch.is_autocast_enabled():
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        o, s = _orig_fla(q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), g=g, beta=beta, **kw)
        if q.shape[2] == 8:
            rec.append(k[:, :, :3].detach())
        return o, s

    O.chunk_gated_delta_rule = spy
    try:
        with AC:
            m(pid)
    finally:
        O.chunk_gated_delta_rule = _orig_fla
    return rec


CKS = [('GM-3', 'gdnm3', 'full_gdnm3_160k', 'gm'), ('GM-3R', 'gdnm3', 'full_gdnm3_s2_160k', 'gm'),
       ('dy@80k', 'v53dy', 'full_v53dy_80k', 'dy'), ('dyR@80k', 'v53dy', 'full_v53dy_s2_80k', 'dy')]
for tag, arch, ck, kind in CKS:
    torch.manual_seed(2024)
    m = build(arch).cuda()
    m.load_state_dict(torch.load(E + ck + '/model.pt', map_location='cpu', weights_only=True), strict=True)
    m.eval()
    P('')
    P('== %s（%s）==' % (tag, ck))
    for pname, pid in PROBES:
        # dy 的 MEM 头是「键前移一位」写入的：位置 t 送进去的是 token t−1 的键，所以用前一个 token 对齐
        ids = (pid.reshape(-1) if kind == 'gm' else torch.cat([pid[:, :1], pid[:, :-1]], dim=1).reshape(-1))
        if kind == 'gm':
            G.MemHeads.keys = keys_with_share(0.5)             # 与训练时一致
            st = layer_stats(gm_keys(m, pid), ids)
        else:
            st = layer_stats(dy_keys(m, pid), ids)
        P('   探针 %-7s 按对加权（全部 token） %s | 只算出现 2–6 次的 token %s' % (
            pname, ' / '.join('%.2f' % a for a, _ in st), ' / '.join('%.2f' % b for _, b in st)))
    del m
    torch.cuda.empty_cache()
open('diag_gm_cos.out', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
