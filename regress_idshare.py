# -*- coding: utf-8 -*-
"""regress_idshare.py — 加上构造开关 mem_identity_share（add_idshare.py）之后，默认路径必须逐位不变
（约定：架构 / 数值改动默认关闭；合入后跑旧 checkpoint 逐位回归 + 初始化哈希回归）。
对比对象：git HEAD 版 open_ash_v3.py（改动前）vs 工作区版（改动后），arch v53dy（开关为 None）。
权重：dy@80k。检查：整段前向 logits 逐位相同；prefill 状态逐位相同；60 步逐 token 解码的 logits 与携带状态逐位相同；
另加一步训练（随机初始化、同一种子、同一批数据）：loss 与全部参数的梯度逐位相同。
由 run_idshare_tests.sh 在两种环境下各跑一次：默认数值路径、dy@80k 的六开关路径（在导入之前用环境变量设置）。"""
import os
import subprocess
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HEAD_SRC = 'open_ash_v3_head.py'
with open(HEAD_SRC, 'wb') as f:                  # 每次都从当前的 HEAD 重新导出，避免用到上一次回归留下的旧副本
    subprocess.run(['git', 'show', 'HEAD:open_ash_v3.py'], stdout=f, check=True)
import open_ash_v3_head as old_mod               # noqa: E402
import open_ash_v3 as new_mod                    # noqa: E402
import train_ab                                  # noqa: E402
from ckpt_guard import assert_zip_integrity      # noqa: E402
from fastdata import load_stream                 # noqa: E402

DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CK = '/mnt/e/OpenASH_loom/full_v53dy_80k/model.pt'
print('numerical path: ' + ('six acceleration switches' if os.environ.get('OPENASH_TRITON_FUSE') else 'default'))
assert_zip_integrity(CK, 'full_v53dy_80k')
sd = torch.load(CK, map_location='cpu', weights_only=True)
torch.manual_seed(2024)
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt').cuda()
val = stream[-200_000:]
bad = 0


def build(which, train=False):
    train_ab.OpenASH_V3 = old_mod.OpenASH_V3 if which == 'old' else new_mod.OpenASH_V3
    torch.manual_seed(2024)
    m = train_ab.build('v53dy')
    if train:
        return m.train().cuda()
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
    del mo, mn, lo, ln
    torch.cuda.empty_cache()

# one training step from the same initialisation on the same batch
torch.manual_seed(2024)
x = torch.randint(1, train_ab.VOC, (8, 384), device=DEV)
y = torch.randint(1, train_ab.VOC, (8, 384), device=DEV)
res = {}
for which in ('old', 'new'):
    m = build(which, train=True)
    with AC:
        loss, _ = m.forward_loss(x, y, fused_ce=True)
    loss.backward()
    res[which] = (loss.detach().clone(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None})
    del m
    torch.cuda.empty_cache()
go, gn = res['old'][1], res['new'][1]
same_grads = go.keys() == gn.keys() and all(torch.equal(go[n], gn[n]) for n in go)
ok_step = torch.equal(res['old'][0], res['new'][0]) and same_grads
bad += (not ok_step)
print('one training step (random init, seed 2024, 8 × 384): loss %.6f / %.6f, %d gradient tensors bitwise equal: %s → %s' % (
    res['old'][0].item(), res['new'][0].item(), len(go), same_grads, 'BITWISE IDENTICAL' if ok_step else '!! DIFFERS'), flush=True)
print('IDSHARE REGRESSION: %s' % ('PASS' if not bad else 'FAIL'))
sys.exit(0 if not bad else 1)
