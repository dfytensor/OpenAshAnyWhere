# -*- coding: utf-8 -*-
"""debug_notready.py — 排查 diag_gm_mem.py 两次在第一次 FLA 调用处报「CUDA driver error: device not ready」的原因：
   逐步执行同样的前置步骤，每步后同步并打印，定位是哪一步之后驱动进入异常状态。"""
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
torch.manual_seed(2024)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print('alloc conf:', torch.cuda.get_allocator_backend(), __import__('os').environ.get('PYTORCH_CUDA_ALLOC_CONF'))
t0 = time.time()


def step(name, fn):
    t = time.time()
    try:
        r = fn()
        torch.cuda.synchronize()
        print('%-44s ok   %.1fs | 已分配 %.2f GB' % (name, time.time() - t, torch.cuda.memory_allocated() / 1e9))
        return r
    except Exception as e:
        print('%-44s FAIL %.1fs | %r' % (name, time.time() - t, e))
        raise


from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
stream = step('load_stream', lambda: load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt'))
print('   device after load:', stream.device, stream.shape, stream.dtype)
if stream.device.type != 'cpu':
    stream = step('stream.cpu()', stream.cpu)
stream = step('stream.cuda()', lambda: stream.cuda())
val = stream[-200_000:]
step('probe to cuda', lambda: torch.stack([val[i:i + 385] for i in range(0, 200000 - 385, 25000)][:8]).cuda())
gm = step('build gdnm', lambda: build('gdnm').cuda())
sd = step('load model.pt (cpu)', lambda: torch.load('/mnt/e/OpenASH_loom/full_gdnm_160k/model.pt', map_location='cpu', weights_only=True))
gm = step('load_state_dict', lambda: (gm.load_state_dict(sd, strict=True), gm)[1])
gm.eval()
del sd
win = step('batch of 32 windows', lambda: torch.stack([val[i:i + 385] for i in range(0, 32 * 400, 400)]))
AC = torch.autocast('cuda', dtype=torch.bfloat16)


def fwd():
    with torch.no_grad(), AC:
        loss, _ = gm.forward_loss(win[:, :384], win[:, 1:], fused_ce=True)
    return loss


loss = step('forward_loss (FLA 第一次调用)', fwd)
print('   loss', loss.item())
step('second forward', fwd)
print('total %.1fs' % (time.time() - t0))
print('DEBUG NOTREADY DONE')
