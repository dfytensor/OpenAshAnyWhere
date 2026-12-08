# -*- coding: utf-8 -*-
"""debug_spy2.py — debug_spy.py 里同样的替换函数一切正常，所以问题出在 diag_gm_mem.py 的执行顺序或数据上。
   这里按 diag 的 B 部分原样重放（同一份语料、同一个模型、同一个替换函数），在每一步后同步，定位失败的那一次调用。"""
import math
import sys
import traceback

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
AC = torch.autocast('cuda', dtype=torch.bfloat16)
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
stream = stream.cuda()
val_stream = stream[-200_000:]
torch.manual_seed(2024)
dm = build('v53dmk').to(DEV)
dm.load_state_dict(torch.load('/mnt/e/OpenASH_loom/full_v53dmk_160k/model.pt', map_location='cpu', weights_only=True), strict=True)
dm.eval()
_orig = O.chunk_gated_delta_rule
STATE = {'zero': True}
REC = []


def spy(q, k, v, g, beta, **kw):
    if torch.is_autocast_enabled():
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o, s = _orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
    if q.shape[2] == 8:
        REC.append((k.detach(), o.detach()))
        if STATE['zero']:
            o = torch.cat([torch.zeros_like(o[:, :, :3]), o[:, :, 3:]], dim=2)
    return o, s


O.chunk_gated_delta_rule = spy
A_SPAN, PREFIX, GAPS, BS, NBATCH = 24, 64, [32, 64, 128, 256, 384], 16, 6


def sync(tag):
    torch.cuda.synchronize()
    return tag


@torch.no_grad()
def per_token_ce(m, ids, tag):
    with AC:
        logits, _ = m(ids)
    sync(tag + ':forward')
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    sync(tag + ':log_softmax')
    return -lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


try:
    for gap in GAPS:
        gen = torch.Generator(device='cpu').manual_seed(99)
        seq_len = PREFIX + A_SPAN + gap + A_SPAN
        lo, hi = PREFIX + A_SPAN + gap - 1, PREFIX + 2 * A_SPAN + gap - 1
        for b in range(NBATCH):
            starts = torch.randint(0, stream.shape[0] - seq_len - 1, (BS,), generator=gen)
            rep, fre = [], []
            for i in starts.tolist():
                pre = stream[i:i + PREFIX]
                A = stream[i + PREFIX:i + PREFIX + A_SPAN]
                gap_tok = stream[i + PREFIX + A_SPAN:i + PREFIX + A_SPAN + gap]
                j = torch.randint(0, stream.shape[0] - A_SPAN - 1, (1,), generator=gen).item()
                rep.append(torch.cat([pre, A, gap_tok, A]))
                fre.append(torch.cat([pre, A, gap_tok, stream[j:j + A_SPAN]]))
            r = torch.stack(rep)
            f = torch.stack(fre)
            sync('gap %d batch %d:stack' % (gap, b))
            ce_r = per_token_ce(dm, r, 'gap %d batch %d rep' % (gap, b))
            ce_f = per_token_ce(dm, f, 'gap %d batch %d fre' % (gap, b))
            print('gap %d batch %d ok | rep %.2f fre %.2f | REC %d | 已分配 %.2f GB' % (
                gap, b, ce_r[:, lo:hi].mean().item(), ce_f[:, lo:hi].mean().item(), len(REC), torch.cuda.memory_allocated() / 1e9), flush=True)
            del ce_r, ce_f, r, f
except Exception:
    traceback.print_exc()
    err = torch.cuda.cudart().cudaGetLastError()
    print('last CUDA error:', err, torch.cuda.cudart().cudaGetErrorString(err))
print('DEBUG SPY2 DONE')
