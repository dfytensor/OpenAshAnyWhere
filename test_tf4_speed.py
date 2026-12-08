# -*- coding: utf-8 -*-
"""test_tf4_speed.py — 第五批（读出免转换 + OPENASH_TRITON_FUSE4：交叉熵直接读 bf16 logits、前向的 logits 留给反向）在完整模型
   （v53dy，bs32×384）上的验证。GPU 空闲时约 5 分钟。前提：六个加速开关里的前五个 + OPENASH_TRITON_FUSE2/3=1（TF3 配置）。
   三种配置（同一进程、同一批数据、同一份权重；融合 AdamW、交叉熵分块 1024 / 4096 与训练链相同；开关在脚本内切换）：
     base      原路径（读出照旧 o.float()；交叉熵拷成 fp32、反向重算）
     +skip     读出免转换（逐位不变）
     +skip+tf4 再加 TF4
   1. 前向 loss 与全部梯度对 base 逐位比较
   2. 耗时：三种配置交替各 8 轮 × 4 步（完整训练步），取第 2–8 轮的中位数
   3. 峰值显存
"""
import statistics
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from train_ab import build                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE and O._CE_BF16_BWD and O._FLA_BF16_IN and O._CE_BF16_GEMM and O._TRITON_FUSE2 and O._FUSE3
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dy').to(DEV)
m.train()
m.ce_chunk = 1024
O._CE_BWD_CHUNK = 4096
named = list(m.named_parameters())
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
batch = torch.stack([stream[s:s + 385] for s in range(1000, 1000 + 32 * 500, 500)]).to(DEV)
X, Y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
del batch
AC = torch.autocast('cuda', dtype=torch.bfloat16)
CFG = {'base': (False, False), '+skip': (True, False), '+skip+tf4': (True, True)}      # (读出免转换, TF4)


def set_cfg(name):
    O._PURE_SKIP, O._TRITON_FUSE4 = CFG[name]


def grads(name):
    set_cfg(name)
    for _, p in named:
        p.grad = None
    with AC:
        loss, _ = m.forward_loss(X, Y, fused_ce=True)
    loss.backward()
    torch.cuda.synchronize()
    return loss.item(), {n: p.grad.detach().clone() for n, p in named if p.grad is not None}


res = {k: grads(k) for k in CFG}
print('=== 1. 前向与梯度对 base ===')
g0 = res['base'][1]
for k in CFG:
    same = sum(1 for n in g0 if torch.equal(res[k][1][n], g0[n]))
    mx = max(((res[k][1][n].float() - g0[n].float()).norm().item() / max(g0[n].float().norm().item(), 1e-30), n) for n in g0)
    print('   %-11s loss %.10f（%s）| 梯度逐位相同 %d/%d | 最大相对差 %.2e（%s）' % (
        k, res[k][0], '逐位相同' if res[k][0] == res['base'][0] else '不同', same, len(g0), mx[0], mx[1]))
del res
torch.cuda.empty_cache()


def run(name, n=4):
    set_cfg(name)
    for _ in range(n):
        opt.zero_grad(set_to_none=False)
        with AC:
            loss, _ = m.forward_loss(X, Y, fused_ce=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
for k in CFG:
    run(k, 3)
torch.cuda.synchronize()
times = {k: [] for k in CFG}
peak = {}
for r in range(8):
    for k in CFG:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        run(k, 4)
        torch.cuda.synchronize()
        times[k].append((time.time() - t) / 4 * 1e3)
        peak[k] = max(peak.get(k, 0), torch.cuda.max_memory_allocated() / 1e9)
med = {k: sorted(v[1:])[3] for k, v in times.items()}
print()
print('=== 2. 完整训练步耗时（bs32×384 = 12288 token；第 2–8 轮中位数）===')
for k in CFG:
    print('   %-11s %6.1f ms  每轮 %.1f–%.1f  | 峰值显存 %.2f GB' % (k, med[k], min(times[k][1:]), max(times[k][1:]), peak[k]))
print('   读出免转换：%+.1f ms（%+.1f%%）| TF4：%+.1f ms（%+.1f%%）| 两项合计：%+.1f ms（%+.1f%%）' % (
    med['+skip'] - med['base'], (med['+skip'] / med['base'] - 1) * 100,
    med['+skip+tf4'] - med['+skip'], (med['+skip+tf4'] / med['+skip'] - 1) * 100,
    med['+skip+tf4'] - med['base'], (med['+skip+tf4'] / med['base'] - 1) * 100))
print('TF4 SPEED TEST DONE')
