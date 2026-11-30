# -*- coding: utf-8 -*-
"""regress_dm_heads.py — 定律 #5 第 (a) 层：架构代码改动后，旧 checkpoint 的数值必须逐位不变
对比对象：git HEAD 版 open_ash_v3.py（改动前）vs 工作区版（dm_heads 参数化后），同为 v53dms（默认 dm_heads=4）
权重：dms@160k（新旗舰）。检查：整段前向 logits 逐位相同；prefill + 逐 token 解码 60 步的 logits 与携带状态逐位相同。
"""
import os
import subprocess
import sys

import torch

torch.cuda.set_per_process_memory_fraction(0.30)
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
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt').cuda()
val = stream[-200_000:]
CK = '/mnt/e/OpenASH_loom/full_v53dms_160k/model.pt'
assert_zip_integrity(CK, 'full_v53dms_160k')
sd = torch.load(CK, map_location='cpu', weights_only=True)


def build(which):
    train_ab.OpenASH_V3 = old_mod.OpenASH_V3 if which == 'old' else new_mod.OpenASH_V3
    torch.manual_seed(2024)
    m = train_ab.build('v53dms')
    ret = m.load_state_dict(sd, strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, ret
    return m.eval().cuda()


def flat(x, out):
    if torch.is_tensor(x):
        out.append(x)
    elif isinstance(x, (tuple, list)):
        for y in x:
            flat(y, out)


def state_diff(a, b):
    fa, fb = [], []
    flat(a, fa)
    flat(b, fb)
    assert len(fa) == len(fb), (len(fa), len(fb))
    worst = 0.0
    for x, y in zip(fa, fb):
        assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
        if x.numel():
            worst = max(worst, (x.float() - y.float()).abs().max().item())
    return worst, len(fa)


bad = 0
for off in (1000, 40000):
    ids = val[off:off + 513].view(1, -1)
    mo, mn = build('old'), build('new')
    with torch.no_grad():
        with AC:
            lo, _ = mo(ids[:, :-1])
            ln, _ = mn(ids[:, :-1])
        d_full = (lo.float() - ln.float()).abs().max().item()
        with AC:
            _, so = mo(ids[:, :256])
            _, sn = mn(ids[:, :256])
        d_st = state_diff(so, sn)[0]
        d_dec, d_state = 0.0, 0.0
        for t in range(256, 316):
            with AC:
                lgo, so = mo(ids[:, t:t + 1], state=so, pos_offset=t)
                lgn, sn = mn(ids[:, t:t + 1], state=sn, pos_offset=t)
            d_dec = max(d_dec, (lgo.float() - lgn.float()).abs().max().item())
            d_state = max(d_state, state_diff(so, sn)[0])
    ok = d_full == 0.0 and d_st == 0.0 and d_dec == 0.0 and d_state == 0.0
    bad += (not ok)
    print('window@%-5d full-sequence logits |Δ|max = %g | prefill state |Δ|max = %g | 60-step decode logits |Δ|max = %g, state |Δ|max = %g (%d state tensors) → %s'
          % (off, d_full, d_st, d_dec, d_state, state_diff(so, sn)[1], 'BITWISE IDENTICAL' if ok else '!! DIFFERS'), flush=True)
    del mo, mn
    torch.cuda.empty_cache()
print('DM_HEADS REGRESSION: %s' % ('PASS (57-arch init check is the other layer)' if not bad else 'FAIL'))
