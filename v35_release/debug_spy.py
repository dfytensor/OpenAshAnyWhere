# -*- coding: utf-8 -*-
"""debug_spy.py — 排查 diag_gm_mem.py 的 B 部分为何在召回探针里报「CUDA driver error: device not ready」：
   dmk@160k 在 (16, 520) 的批上，分四种情况各做一次前向 + log_softmax，每步后同步：
     不装替换函数 | 装了但不置零、不记录 | 装了只置零 | 装了只记录（REC 累积）
   再连续跑 12 次同样尺寸的前向（模拟召回探针的多次调用），看是不是累积出来的。"""
import sys
import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

dm = build('v53dmk').to(DEV)
dm.load_state_dict(torch.load('/mnt/e/OpenASH_loom/full_v53dmk_160k/model.pt', map_location='cpu', weights_only=True), strict=True)
dm.eval()
ids = (torch.randint(1, 23004, (16, 520), device=DEV))
_orig = O.chunk_gated_delta_rule
STATE = {'zero': False, 'rec': False}
REC = []


def spy(q, k, v, g, beta, **kw):
    if torch.is_autocast_enabled():
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o, s = _orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
    if q.shape[2] == 8:
        if STATE['rec']:
            REC.append((k.detach(), o.detach()))
        if STATE['zero']:
            o = torch.cat([torch.zeros_like(o[:, :, :3]), o[:, :, 3:]], dim=2)
    return o, s


def once(tag):
    try:
        with torch.no_grad(), AC:
            logits, _ = dm(ids)
            torch.cuda.synchronize()
            lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            v = lp[:, :10, :50].sum().item()
        torch.cuda.synchronize()
        print('%-34s ok  (logits %s %s, lp sum %.3f, 已分配 %.2f GB)' % (tag, tuple(logits.shape), logits.dtype, v, torch.cuda.memory_allocated() / 1e9))
    except Exception as e:
        print('%-34s FAIL %r' % (tag, e))
        raise


once('不装替换函数')
O.chunk_gated_delta_rule = spy
STATE.update(zero=False, rec=False)
once('装了，不置零不记录')
STATE.update(zero=True, rec=False)
once('装了，只置零')
STATE.update(zero=False, rec=True)
for i in range(12):
    once('装了，只记录（第 %d 次）' % (i + 1))
STATE.update(zero=True, rec=False)
for i in range(12):
    once('装了，只置零（第 %d 次）' % (i + 1))
O.chunk_gated_delta_rule = _orig
print('DEBUG SPY DONE')
