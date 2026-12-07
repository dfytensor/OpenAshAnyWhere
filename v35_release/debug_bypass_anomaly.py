# -*- coding: utf-8 -*-
"""debug_bypass_anomaly.py — 旁路计时出现反常（FFN 置零后每步从 235 ms 掉到 89 ms，远超 FFN 本身的耗时），
   逐步打印耗时、loss、梯度范数是否有限，判断是数值问题（NaN）还是计时假象。约 1.5 分钟。"""
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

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
STATE = {'ffn': False}
for lay in m.decoder_layers:
    ff = lay.ffn
    ff._orig_forward = ff.forward

    def ffn_fwd(self, x):
        y = self._orig_forward(x)
        return torch.zeros_like(y) if STATE['ffn'] else y
    ff.forward = ffn_fwd.__get__(ff, ff.__class__)


def run(tag, n=6):
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.time()
        OPT.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        torch.cuda.synchronize()
        t1 = time.time()
        loss.backward()
        torch.cuda.synchronize()
        t2 = time.time()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        OPT.step()
        torch.cuda.synchronize()
        t3 = time.time()
        out.append('fwd %.1f bwd %.1f opt %.1f | loss %.4f | gn %s' % ((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, loss.item(),
                                                                      'NaN' if torch.isnan(gn) else ('inf' if torch.isinf(gn) else '%.3f' % gn.item())))
    print('%-10s %s' % (tag, ' || '.join(out)), flush=True)


run('warm', 3)
run('base')
STATE['ffn'] = True
run('ffn-zero')
STATE['ffn'] = False
run('base-again')
print('DEBUG BYPASS ANOMALY DONE')
