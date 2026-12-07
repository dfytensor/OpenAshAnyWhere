# -*- coding: utf-8 -*-
"""debug_moe_grad.py — TF2 配置下梯度是否逐次运行确定，以及 MoE 全选中快路径开 / 关时梯度差在哪些张量上（约 3 分钟）。
   关、开各跑三次，比较：关对关（运行的确定性）、开对开、关对开（快路径是否等价）。"""
import hashlib
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import triton_ops as tops                                          # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
tops._FUSE3 = False
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
stream = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
st = torch.cat([d.long() for d in stream])
del stream
batch = torch.stack([st[s:s + 900] for s in range(1000, 1000 + 32 * 1000, 1000)]).to(DEV)
del st
X = batch[:, :384]
Y = batch[:, 1:385]
AC = torch.autocast('cuda', dtype=torch.bfloat16)
print('flags: TF2=%s TF3=%s' % (O._TRITON_FUSE2, tops._FUSE3), flush=True)


def grads(fast):
    for lay in m.decoder_layers:
        lay.ffn.fast_all_selected = fast
    for _, p in m.named_parameters():
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.cuda.synchronize()
    return loss.item(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


def h(g):
    return hashlib.sha256(''.join(hashlib.sha256(g[k].float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
                                   for k in sorted(g)).encode()).hexdigest()[:16]


G = {}
for tag, fast in (('off1', False), ('off2', False), ('off3', False), ('on1', True), ('on2', True), ('on3', True)):
    G[tag] = grads(fast)
    print('%s: loss %.10f grad-hash %s' % (tag, G[tag][0], h(G[tag][1])), flush=True)


def nd(a, b):
    return [k for k in G[a][1] if not torch.equal(G[a][1][k], G[b][1][k])]


for a, b in (('off1', 'off2'), ('off2', 'off3'), ('on1', 'on2'), ('on2', 'on3'), ('off1', 'on1'), ('off2', 'on1'), ('off3', 'on3')):
    d = nd(a, b)
    print('%s 对 %s：有差别的张量 %d 个 %s' % (a, b, len(d), d[:6]))
    if d:
        k = d[0]
        x, y = G[a][1][k].float(), G[b][1][k].float()
        print('     例：%s 相对 L2 %.2e，最大 %.2e（范数 %.3e）' % (k, ((x - y).norm() / y.norm()).item(), (x - y).abs().max().item(), y.norm().item()))
print('DEBUG MOE GRAD DONE')
