# -*- coding: utf-8 -*-
"""extrap_probe.py — 定位 extrap_diag.py 自检里的 2.74 差异：同一段输入重复前向，逐阶段比较，找出第一个不一致的阶段；
   并比较 fp32 / autocast bf16 两种精度下的可重复性。GPU 必须空闲：bash run_extrap_probe.sh"""
import sys

sys.path.insert(0, '/mnt/f/OpenASH2605/frsm37_threeq_60m')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
import torch.nn.functional as F

from model import FRSMASHv37
from fla.ops.hgrn import chunk_hgrn
from fla.ops.gla import chunk_gla

OUT = '/mnt/f/OpenASH2605/frsm37_threeq_60m'
DEV = 'cuda'
VS, HID, NHEAD, NLAYER = 23006, 448, 8, 7
L = []
torch.set_grad_enabled(False)
m = FRSMASHv37(VS, HID, NHEAD, NLAYER).to(DEV)
ck = torch.load(OUT + '/checkpoints/frsm37_60m_pretrain_final.pth', map_location='cpu', weights_only=False)
m.load_state_dict(ck['model'], strict=True)
m.eval()


def P(s=''):
    print(s, flush=True)
    L.append(s)


def stages(ids):
    """与 FRSMASHv37.forward 同构，留下每个阶段的张量。"""
    out = []
    B, T = ids.shape
    x_emb = m.em(ids) + m.pe[:T]
    out.append(('x_emb', x_emb))
    h = x_emb
    for i, layer in enumerate(m.layers):
        hn = layer.norm1(h)
        so, s = layer.ssm(hn, None)
        out.append(('L%d.ssm_out' % i, so))
        h1 = h + so
        h2 = h1 + layer.ffn(layer.norm2(h1))
        out.append(('L%d.h' % i, h2))
        h = h2
    x_ash = m.final_norm(h)
    inp = m.mem_input_proj(x_emb)
    Hs, _ = m.slow_cell(inp, torch.zeros(B, m.D, device=DEV))
    x_mem = m.mem_norm(m.mem_proj(Hs))
    ro = m.recall(x_emb)
    x_rec = m.recall_norm(ro)
    fus = m.fusion_norm(x_ash + x_mem + x_emb) + x_rec
    out += [('x_ash', x_ash), ('slow_H', Hs), ('x_mem', x_mem), ('recall_out', ro), ('x_recall', x_rec), ('fused', fus)]
    return out, m.head(fus)


def cmp(a, b):
    return ' '.join('%s:%.1e' % (n, (x - y).abs().max().item()) for (n, x), (_, y) in zip(a[0], b[0]))


def logit_diff(a, b):
    return 'max|dlogit| %.3e  max|logit| %.2f' % ((a[1] - b[1]).abs().max().item(), a[1].abs().max().item())


for tf32 in (False, True):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    P('')
    P('==== torch matmul TF32 = %s ====' % tf32)
    for T in (512, 2048):
        ids = torch.randint(1, VS, (2, T), device=DEV)
        P('-- T=%d fp32' % T)
        a = stages(ids); b = stages(ids); c = stages(ids)
        P('  原样第 1 次 对 第 2 次: %s' % logit_diff(a, b))
        P('  原样第 2 次 对 第 3 次: %s' % logit_diff(b, c))
        P('  第 2 次对第 3 次 逐阶段: %s' % cmp(b, c))
        P('  第 1 次对第 3 次 逐阶段: %s' % cmp(a, c))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            a2 = stages(ids); b2 = stages(ids); c2 = stages(ids)
        P('-- T=%d autocast bf16' % T)
        P('  第 1 次 对 第 2 次: %s' % logit_diff(a2, b2))
        P('  第 2 次 对 第 3 次: %s' % logit_diff(b2, c2))
        P('  第 2 次对第 3 次 逐阶段: %s' % cmp(b2, c2))

# 单个算子的可重复性
P('')
P('==== 单算子：chunk_hgrn / chunk_gla 重复调用 ====')
g = torch.Generator(device=DEV).manual_seed(0)
x = torch.randn(2, 4096, 448, device=DEV); gg = -torch.rand(2, 4096, 448, device=DEV) * 0.1
r = [chunk_hgrn(x, gg, initial_state=None, output_final_state=True)[0] for _ in range(4)]
P('chunk_hgrn fp32: %s' % ' '.join('%.1e' % (r[0] - r_).abs().max().item() for r_ in r[1:]))
q = torch.randn(2, 4096, 8, 64, device=DEV); k = torch.randn(2, 4096, 8, 64, device=DEV)
v = torch.randn(2, 4096, 8, 64, device=DEV); lg = F.logsigmoid(torch.randn(2, 4096, 8, 64, device=DEV) * 0.1 + 8.0)
r = [chunk_gla(q, k, v, lg, initial_state=None, output_final_state=True)[0] for _ in range(4)]
P('chunk_gla fp32:   %s   (|o| max %.3f)' % (' '.join('%.1e' % (r[0] - r_).abs().max().item() for r_ in r[1:]), r[0].abs().max().item()))
r = [chunk_gla(q.bfloat16(), k.bfloat16(), v.bfloat16(), lg, initial_state=None, output_final_state=True)[0].float() for _ in range(4)]
P('chunk_gla bf16:   %s   (|o| max %.3f)' % (' '.join('%.1e' % (r[0] - r_).abs().max().item() for r_ in r[1:]), r[0].abs().max().item()))
# 整段 与 分段（每 512 一段、携带状态）是否一致 —— 「状态携带」这条路对不对
r = chunk_gla(q, k, v, lg, initial_state=None, output_final_state=True)[1]
st = None
for s in range(0, 4096, 512):
    o, st = chunk_gla(q[:, s:s + 512].contiguous(), k[:, s:s + 512].contiguous(), v[:, s:s + 512].contiguous(), lg[:, s:s + 512].contiguous(),
                      initial_state=st, output_final_state=True)
P('chunk_gla 整段末状态 对 8×512 分段携带末状态: %.3e（状态范数 %.3f）' % ((r - st).abs().max().item(), r.norm().item()))
r = chunk_hgrn(x, gg, initial_state=None, output_final_state=True)[1]
st = None
for s in range(0, 4096, 512):
    _, st = chunk_hgrn(x[:, s:s + 512].contiguous(), gg[:, s:s + 512].contiguous(), initial_state=st, output_final_state=True)
P('chunk_hgrn 整段末状态 对 8×512 分段携带末状态: %.3e（状态范数 %.3f）' % ((r - st).abs().max().item(), r.norm().item()))
open(OUT + '/extrap_probe.out', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('PROBE DONE')
