# -*- coding: utf-8 -*-
"""timing_pathway_cost.py — 用「只计时、不管语义」的旁路量 dmk 各部件在真实训练步里占多少时间（约 4 分钟，GPU 空闲时跑）。
   做法：把某个部件临时替换成返回全零（或恒等）的同形状结果，其余照常，比较完整训练步的耗时；差值 = 该部件的前向 + 反向。
   剖析器会把小 kernel 的耗时高估，所以这里不用剖析器，只用墙钟。配置 = TF2（NOPE-1 两条臂的数值路径），融合 AdamW。
     base        现状
     -cstream    衰减最大值扫描 + gen_model 旁路
     -combined   再把 combined 投影旁路
     -mainfla    主记忆的 FLA 调用旁路（8 头 × 240；打包与读出照常）
     -sidefla    侧记忆的 FLA 调用旁路（4 头 × 96）
     -readout    主记忆读出旁路（aux 读出 bmm 之后的混合与门控 RMS：直接返回 out_l，不再加主记忆读出）
     -ffn        每层的 FFN 输出置零（MoE 两个专家的 6 个矩阵乘及其反向）
     -sidemem    侧记忆整条旁路（FLA + 读出）：与 -sidefla 的差 = 侧记忆的投影与读出
   输出写 timing_pathway_cost.out。"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import triton_ops as tops                                          # noqa: E402
import open_ash_v3 as O                                            # noqa: E402
import fused_hot_ops as FH                                         # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmn').to(DEV)
m.train()
m.ce_chunk = 1024
O._CE_BWD_CHUNK = 4096
stream = torch.load('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_30000_384.pt', map_location='cpu', weights_only=True)
st = torch.cat([d.long() for d in stream])
del stream
batch = torch.stack([st[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
del st
X, Y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
del batch
AC = torch.autocast('cuda', dtype=torch.bfloat16)
OPT = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
STATE = {}


def flag(k):
    return STATE.get(k, False)


# ---- 旁路桩 ----
_orig_decay, _orig_gen = tops.DecayScanFn.apply, tops.gen_model_fused


def decay_bypass(c, state, v, b):
    return torch.zeros_like(c) if flag('cstream') else _orig_decay(c, state, v, b)


def gen_bypass(*a, **k):
    if flag('cstream'):
        e = a[4]
        return torch.zeros((e.shape[0], e.shape[1], e.shape[2], e.shape[3]), dtype=torch.float32, device=e.device)
    return _orig_gen(*a, **k)


tops.DecayScanFn.apply = staticmethod(decay_bypass)
tops.gen_model_fused = gen_bypass


class _ZeroCombined(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        if flag('combined'):
            return x.new_zeros((x.shape[0], x.shape[1], 3 * x.shape[2]))
        return self.inner(x)


for lay in m.decoder_layers:
    a = lay.self_attention_linear
    a.combined = _ZeroCombined(a.combined)

_orig_fla = O.chunk_gated_delta_rule


def fla_bypass(q, k, v, g, beta, **kw):
    heads = q.shape[2]
    if (heads == 8 and flag('mainfla')) or (heads != 8 and flag('sidefla')):
        o = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        s = torch.zeros((q.shape[0], heads, k.shape[-1], v.shape[-1]), dtype=torch.float32, device=q.device)
        return o, s
    return _orig_fla(q=q, k=k, v=v, g=g, beta=beta, **kw)


O.chunk_gated_delta_rule = fla_bypass

_orig_mix, _orig_gro = FH.read_mix, FH.gated_rms_out


def mix_bypass(o, aux, mix):
    if flag('readout'):
        return torch.zeros_like(o)
    return _orig_mix(o, aux, mix)


def gro_bypass(o, gate, acc=None, eps=1e-6, o2=None):
    if flag('readout'):
        return acc
    return _orig_gro(o, gate, acc, eps, o2)


FH.read_mix, FH.gated_rms_out = mix_bypass, gro_bypass

_orig_dm_o = {}


def wrap_dm_o(mod):
    def f(x):
        if flag('sideout'):
            return torch.zeros((x.shape[0], x.shape[1], mod.weight.shape[0]), dtype=x.dtype, device=x.device)
        return mod._orig_forward(x)
    return f


for i, lay in enumerate(m.decoder_layers):
    a = lay.self_attention_linear
    a.dm_o._orig_forward = a.dm_o.forward
    a.dm_o.forward = wrap_dm_o(a.dm_o)
    ff = lay.ffn
    ff._orig_forward = ff.forward

    def ffn_fwd(self, x, _f=ff):
        y = self._orig_forward(x)
        return torch.zeros_like(y) if flag('ffn') else y
    ff.forward = ffn_fwd.__get__(ff, ff.__class__)


def run(n=4):
    for _ in range(n):
        OPT.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        OPT.step()


NAMES = ['base', '-cstream', '-cstream-combined', '-mainfla', '-sidefla', '-sidefla-sideout', '-readout', '-ffn']
ON = {'-cstream': ['cstream'], '-cstream-combined': ['cstream', 'combined'], '-mainfla': ['mainfla'], '-sidefla': ['sidefla'],
      '-sidefla-sideout': ['sidefla', 'sideout'], '-readout': ['readout'], '-ffn': ['ffn']}
for _ in range(3):
    run(1)
torch.cuda.synchronize()
times = {n: [] for n in NAMES}
for r in range(8):
    for n in NAMES:
        STATE.clear()
        STATE.update({k: True for k in ON.get(n, [])})
        t = time.time()
        run(4)
        torch.cuda.synchronize()
        times[n].append((time.time() - t) / 4 * 1e3)
STATE.clear()
med = {n: statistics.median(v[1:]) for n, v in times.items()}
b = med['base']
print('params %s' % f'{sum(p.numel() for p in m.parameters()):,}')
print()
print('=== 完整训练步耗时（旁路 = 该部件返回全零 / 恒等；8 轮中位数；括号内为对 base 的差）===')
for n in NAMES:
    print('   %-18s %6.1f ms  (%+5.1f ms, %+5.1f%%)  每轮 %.1f–%.1f' % (
        n, med[n], med[n] - b, (med[n] / b - 1) * 100, min(times[n][1:]), max(times[n][1:])))
print()
print('=== 各部件的前向 + 反向（ms；由旁路差值得到，都在 base = %.1f ms 里）===' % b)
rows = [
    ('主记忆的 FLA 调用（8 头 × 240）', b - med['-mainfla']),
    ('侧记忆的 FLA 调用（4 头 × 96）', b - med['-sidefla']),
    ('侧记忆的读出投影 dm_o（及其反向）', med['-sidefla'] - med['-sidefla-sideout']),
    ('主记忆读出：混合 + 门控 RMS + 与侧记忆、out_l 的相加', b - med['-readout']),
    ('衰减最大值扫描 + gen_model', b - med['-cstream']),
    ('combined 投影（3 × 768）', med['-cstream'] - med['-cstream-combined']),
    ('FFN（2 个专家）', b - med['-ffn']),
]
for name, v in rows:
    print('   %-44s %6.1f ms  (%4.1f%%)' % (name, v, v / b * 100))
print('   其余（q / k / 门 / 侧记忆的输入投影、身份码本查表、打包、归一化、残差、交叉熵、优化器、发射开销）约 %.1f ms' % (
    b - sum(v for _, v in rows)))
print('PATHWAY COST DONE')
