# -*- coding: utf-8 -*-
"""regress_shift_decode.py — 移位变体的 O(1) 解码路径补齐后的两层验证（与训练并行：显存上限约 1.4GB，数据留在 CPU）
A. 定律 #5：git HEAD 版（解码未移位）vs 工作区版
   - v53dms @ dms@160k（开关关闭）：整段前向 / prefill 状态 / 60 步解码的 logits 与状态 → 必须逐位相同
   - v53dmk @ dmk@80k、v53dsk @ dsk@80k（开关开启）：整段前向与 prefill 的 logits → 必须逐位相同
     （训练与官方 bench 只走这两条路径，解码补丁不得触及）
B. 解码一致性：整段前向 vs 「prefill 256 + 逐 token 解码 256 步」与「prefill 256 + 续块 128 + 解码 128 步」
   工作区版（解码已移位）对比 HEAD 版（解码未移位）：补丁应显著降低偏差，且一致性与 dms 同量级
"""
import os
import subprocess
import sys

import torch

torch.cuda.set_per_process_memory_fraction(0.058)
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HEAD_SRC = 'open_ash_v3_head.py'
if not os.path.exists(HEAD_SRC):
    with open(HEAD_SRC, 'wb') as f:
        subprocess.run(['git', 'show', 'HEAD:open_ash_v3.py'], stdout=f, check=True)
import open_ash_v3_head as old_mod
import open_ash_v3 as new_mod
import train_ab
from ckpt_guard import assert_zip_integrity
from fastdata import load_stream

DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')   # CPU
val = stream[-200_000:]
del stream
CK = {'v53dms': '/mnt/e/OpenASH_loom/full_v53dms_160k/model.pt',
      'v53dmk': '/mnt/e/OpenASH_loom/full_v53dmk_80k/model.pt',
      'v53dsk': '/mnt/e/OpenASH_loom/full_v53dsk_80k/model.pt'}
SD = {}
for arch, p in CK.items():
    assert_zip_integrity(p, p.split('/')[-2])
    SD[arch] = torch.load(p, map_location='cpu', weights_only=True)


def build(arch, which):
    train_ab.OpenASH_V3 = old_mod.OpenASH_V3 if which == 'old' else new_mod.OpenASH_V3
    torch.manual_seed(2024)
    m = train_ab.build(arch)
    ret = m.load_state_dict(SD[arch], strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, (arch, ret)
    return m.eval().to(DEV)


def tensors(st, skip_prev):
    """展开模型级状态（7 个层状态的列表）里的全部张量。层状态 = (e, kv 槽位, conv_buf)；
    新版移位变体的 kv 槽位 = (s_kv, s_dm, k_prev)，skip_prev=True 时不取 k_prev（HEAD 版没有这一位）。"""
    out = []

    def rec(x):
        if torch.is_tensor(x):
            out.append(x)
        elif isinstance(x, (tuple, list)):
            for y in x:
                rec(y)

    for layer_st in st:
        rec(layer_st[0])
        rec(layer_st[1][:2] if skip_prev else layer_st[1])
        for y in layer_st[2:]:
            rec(y)
    return out


def state_diff(a, b, skip_a, skip_b):
    fa, fb = tensors(a, skip_a), tensors(b, skip_b)
    assert len(fa) == len(fb), (len(fa), len(fb))
    worst = 0.0
    for x, y in zip(fa, fb):
        assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
        if x.numel():
            worst = max(worst, (x.float() - y.float()).abs().max().item())
    return worst, len(fa)


def dev(A, B):
    return ((A - B).abs().mean().item(), (A - B).abs().max().item(),
            (A.argmax(-1) == B.argmax(-1)).float().mean().item() * 100)


@torch.no_grad()
def consistency(m, ids, P=256, C=128):
    """整段前向 vs (1) prefill P + 逐 token 解码；(2) prefill P + 续块 C（s>1，携带状态）+ 逐 token 解码"""
    T = ids.shape[1] - 1
    with AC:
        full, _ = m(ids[:, :-1])
    full = full.float()[0]
    sd = full.std().item()
    out = {}
    with AC:
        _, st = m(ids[:, :P])
    inc = []
    for t in range(P, T):
        with AC:
            lg, st = m(ids[:, t:t + 1], state=st, pos_offset=t)
        inc.append(lg[0, 0].float())
    out['逐 token 256 步'] = dev(full[P:], torch.stack(inc, 0))
    del st, inc
    with AC:
        _, st = m(ids[:, :P])
        lg_c, st = m(ids[:, P:P + C], state=st, pos_offset=P)
    inc2 = [x for x in lg_c[0].float().unbind(0)]
    for t in range(P + C, T):
        with AC:
            lg, st = m(ids[:, t:t + 1], state=st, pos_offset=t)
        inc2.append(lg[0, 0].float())
    out['续块 128 + 解码 128'] = dev(full[P:], torch.stack(inc2, 0))
    del st, inc2, lg_c
    return out, sd


bad = 0
print('=== A. 定律 #5：HEAD 版 vs 工作区版（训练/bench 路径逐位；dms 另查 60 步解码）===', flush=True)
for arch, dec_steps in (('v53dms', 60), ('v53dmk', 0), ('v53dsk', 0)):
    ids = val[1000:1000 + 513].view(1, -1).to(DEV)
    shift = False        # 2026-12-05 起 HEAD 已含解码补丁，两侧状态布局相同：直接全量比较
    mo, mn = build(arch, 'old'), build(arch, 'new')
    with torch.no_grad():
        with AC:
            lo, _ = mo(ids[:, :-1])
            ln, _ = mn(ids[:, :-1])
        d_full = (lo.float() - ln.float()).abs().max().item()
        del lo, ln
        with AC:
            _, so = mo(ids[:, :256])
            _, sn = mn(ids[:, :256])
        n_st = state_diff(so, sn, False, shift)[1]
        d_st = state_diff(so, sn, False, shift)[0]
        d_dec, d_state = 0.0, 0.0
        if dec_steps:
            for t in range(256, 256 + dec_steps):
                with AC:
                    lgo, so = mo(ids[:, t:t + 1], state=so, pos_offset=t)
                    lgn, sn = mn(ids[:, t:t + 1], state=sn, pos_offset=t)
                d_dec = max(d_dec, (lgo.float() - lgn.float()).abs().max().item())
                d_state = max(d_state, state_diff(so, sn, False, False)[0])
    ok = d_full == 0.0 and d_st == 0.0 and d_dec == 0.0 and d_state == 0.0
    bad += (not ok)
    print('  %-7s 整段前向 logits |Δ|max = %g | prefill 状态 |Δ|max = %g（%d 个共同张量）| 解码 %d 步 logits |Δ|max = %g，状态 |Δ|max = %g → %s'
          % (arch, d_full, d_st, n_st, dec_steps, d_dec, d_state, 'BITWISE IDENTICAL' if ok else '!! DIFFERS'), flush=True)
    del mo, mn, so, sn
    torch.cuda.empty_cache()

print()
print('=== B. 解码一致性（整段前向 vs 增量；autocast bf16；偏差 = logits |Δ| 均值 / 整段 logits 标准差）===', flush=True)
for arch in ('v53dms', 'v53dmk', 'v53dsk'):
    for which in ('old', 'new'):
        ids = val[1000:1000 + 513].view(1, -1).to(DEV)
        m = build(arch, which)
        with torch.no_grad():
            res, sd = consistency(m, ids)
        print('  %-7s %-3s' % (arch, 'HEAD' if which == 'old' else '工作区'), end=' | ', flush=True)
        for k, (dm, dx, ag) in res.items():
            print('%s: |Δ| 均值 %.4f（std 的 %4.1f%%）max %.3f | argmax 一致 %5.2f%%' % (k, dm, dm / sd * 100, dx, ag), end=' | ', flush=True)
        print(flush=True)
        del m
        torch.cuda.empty_cache()
print()
print('SHIFT DECODE REGRESSION (law #5 layer): %s' % ('PASS' if not bad else 'FAIL'))
print('peak VRAM allocated: %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
