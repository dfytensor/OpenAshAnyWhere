# -*- coding: utf-8 -*-
"""hash_fused_step.py — 固定种子、固定批次下把 v53dmk 的数值指纹打印出来（约 1 分钟，GPU 空闲时跑）：
     ① 一次前向 + 反向：loss 与全部参数梯度的哈希
     ② 两段 384 的续块前向（状态传递）：第二段隐藏态的哈希
     ③ 续块状态上 60 步增量解码：logits 的哈希
   用途：改代码前后各跑一次（同样的环境变量），逐字节比较输出 = 该配置下数值逐位不变。
   用法：OPENASH_...=1 python hash_fused_step.py [起始偏移=1000]
"""
import hashlib
import os
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import open_ash_v3 as O                                           # noqa: E402
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True                       # 与 train_ab.py 一致
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
ARCH = os.environ.get('HASH_ARCH', 'v53dmk')          # 默认 = 此前的行为；精简版用 HASH_ARCH=v53dy（run_hash_dy.sh）
torch.manual_seed(2024)
m = build(ARCH).to(DEV)
m.train()
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
off = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
batch = torch.stack([stream[s:s + 900] for s in range(off, off + 32 * 1000, 1000)]).to(DEV)   # 32 × 900
del stream
X = batch[:, :384]
AC = torch.autocast('cuda', dtype=torch.bfloat16)
print('arch %s | flags: CEB=%s TF=%s FP=%s FB=%s CG=%s TF2=%s TF3=%s TF4=%s' % (
    ARCH, O._CE_BF16_BWD, O._TRITON_FUSE, O._FUSE_FLAPACK,
    getattr(O, '_FLA_BF16_IN', False), getattr(O, '_CE_BF16_GEMM', False), getattr(O, '_TRITON_FUSE2', False),
    getattr(O, '_FUSE3', False), getattr(O, '_TRITON_FUSE4', False)))


def h(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


with AC:
    loss, _ = m.forward_loss(X, batch[:, 1:385], fused_ce=True)
loss.backward()
torch.cuda.synchronize()
gs = [h(p.grad) for _, p in named if p.grad is not None]
print('1) loss %.10f | grad-hash %s (%d tensors)' % (loss.item(), hashlib.sha256(''.join(gs).encode()).hexdigest()[:16], len(gs)))
m.zero_grad(set_to_none=True)
with torch.no_grad():
    with AC:
        h1, st = m._hidden(X, None, 0)
        h2, st2 = m._hidden(batch[:, 384:768], st, 384)
        torch.cuda.synchronize()
        print('2) hidden2-hash %s | mean %.10f' % (h(h2), h2.float().mean().item()))
        outs, st_d = [], st2
        for t in range(60):
            lo, st_d = m.forward(batch[:, 768 + t:769 + t], st_d, 768 + t)
            outs.append(lo)
        dec = torch.cat(outs, 0)
        torch.cuda.synchronize()
        print('3) decode60-hash %s | mean %.10f | argmax-hash %s' % (
            h(dec), dec.float().mean().item(), hashlib.sha256(dec.argmax(-1).cpu().numpy().tobytes()).hexdigest()[:16]))
print('peak VRAM %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
print('HASH FUSED STEP DONE')
