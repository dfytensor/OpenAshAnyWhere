# -*- coding: utf-8 -*-
"""smoke_dn.py — v53dn（MEM 永久头消融）冒烟
1) 参数量与 dms 相同、mem_heads=0
2) 功能检查：前 3 个头的衰减参数能拿到梯度（dms 中恒为 0）
3) 解码一致性：载入 dms@80k 权重后 prefill vs 逐 token 解码（验证 mem_heads=0 的解码分支）
4) 与 dms 同权重的前向输出确实不同（证明强制确实被移除）"""
import sys

import torch

torch.cuda.set_per_process_memory_fraction(0.15)
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build

DEV = 'cuda'
torch.manual_seed(2024)
raw = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt',
                 map_location='cpu', weights_only=True)
stream = torch.cat([d.long() for d in raw])
ids = torch.stack([stream[i:i + 257] for i in range(1000, 1000 + 8 * 503, 503)]).cuda()   # (8, 257)
AC = torch.autocast('cuda', dtype=torch.bfloat16)


def load(arch, sd):
    torch.manual_seed(2024)
    m = build(arch)
    ret = m.load_state_dict(sd, strict=False)
    assert len(ret.missing_keys) == 0 and len(ret.unexpected_keys) == 0, ret
    return m.eval().cuda()


sd_dms = torch.load('/mnt/f/OpenASH2605/full_v53dms_80k/model.pt', map_location='cpu', weights_only=True)
dn = load('v53dn', sd_dms)
n_dn = sum(p.numel() for p in dn.parameters())
a0 = dn.decoder_layers[0].self_attention_linear
print('1) v53dn params %d（dms 105197148）| mem_heads=%d state_split=%s' % (n_dn, a0.mem_heads, a0.state_split))

# 2) 梯度检查（训练态、小批）
dn.train()
x, y = ids[:, :128], ids[:, 1:129]
with AC:
    loss, _ = dn.forward_loss(x, y, fused_ce=True)
loss.backward()
g = dn.decoder_layers[0].self_attention_linear.kv_loga.grad
print('2) kv_loga 梯度（第 0 层，逐头）:', ' '.join('%.2e' % v for v in g.tolist()))
print('   前 3 头（MEM 位）梯度均非零: %s' % all(abs(v) > 0 for v in g[:3].tolist()))
dms = load('v53dms', sd_dms)
dms.train()
with AC:
    loss_d, _ = dms.forward_loss(x, y, fused_ce=True)
loss_d.backward()
gd = dms.decoder_layers[0].self_attention_linear.kv_loga.grad
print('   对照 dms 同位置梯度:', ' '.join('%.2e' % v for v in gd.tolist()))
dn.eval()
dms.eval()

# 4) 同权重前向确实不同
with torch.no_grad():
    with AC:
        o_dn, _ = dn(ids[:, :-1])
        o_dms, _ = dms(ids[:, :-1])
print('4) 同权重（dms@80k）前向 logits |Δ| 均值 %.4f（应明显大于 0）' % (o_dn.float() - o_dms.float()).abs().mean().item())
del dms
torch.cuda.empty_cache()


# 3) 解码一致性
@torch.no_grad()
def consistency(m, P=128, T=256):
    with AC:
        full, _ = m(ids[0:1, :T])
    full = full.float()[0]
    with AC:
        _, st = m(ids[0:1, :P])
    inc = []
    for t in range(P, T):
        with AC:
            lg, st = m(ids[0:1, t:t + 1], state=st, pos_offset=t)
        inc.append(lg[0, 0].float())
    inc = torch.stack(inc, 0)
    A, B = full[P:], inc
    return (A - B).abs().mean().item(), (A.argmax(-1) == B.argmax(-1)).float().mean().item() * 100, st


dm, ag, st = consistency(dn)
print('3) 解码一致性（dn 载 dms@80k 权重，prefill 128 + 逐 token 128 步）: logits|Δ| 均值 %.4f | argmax 一致 %.2f%%' % (dm, ag))


def state_bytes(st):
    tot = [0]

    def rec(x):
        if torch.is_tensor(x):
            tot[0] += x.numel() * x.element_size()
        elif isinstance(x, (tuple, list)):
            for y in x:
                rec(y)
    rec(st)
    return tot[0]


print('   携带状态 %.2f MB' % (state_bytes(st) / 1e6))
print('DN SMOKE OK')
