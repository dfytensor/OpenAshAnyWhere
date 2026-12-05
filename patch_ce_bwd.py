# -*- coding: utf-8 -*-
"""patch_ce_bwd.py — v5.3-CEB：FusedCrossEntropy 的反向加速（默认关闭，环境变量 OPENASH_CE_BF16_BWD=1 开启）

依据（2026-12-05 的剖析）：反向传播占训练步的 72%，其中 FusedCrossEntropyBackward 约 57 ms（反向的 18%）。
两个实现层面的原因：
  1. 分块 256 个 token：48 块，每块 3 次 fp32 矩阵乘，并把权重梯度（70 MB）读改写 48 遍；
  2. 用 fp32：模型其余各层的梯度都在 bf16 下算。
改法：两个大矩阵乘（gx = p @ W、gW 块 = p^T @ x）改在 bf16 下做，块放大到 OPENASH_CE_BWD_CHUNK（默认 1024），
权重梯度各块先各自算出、最后只累加一次；logits 的重算不变。
默认路径逐字不变 → 此前全部 run 逐位一致（定律 #5）。用法：python patch_ce_bwd.py
后续修改（2026-12-05 16:30，直接改在 open_ash_v3.py 里，本脚本不再重放）：权重梯度从「各块都留着、最后一次性求和」改成按块
顺序原地累加——原做法多占约 1.7 GB 显存，学习率探测里撞过一次显存不足；耗时相同，确定性不变。
"""
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
p = r'F:\OpenASH2605\open_ash_v3.py'
raw = open(p, 'rb').read().decode('utf-8')
nl = '\r\n' if '\r\n' in raw else '\n'
src = raw.replace('\r\n', '\n')

OLD_HEAD = '''    @staticmethod
    def backward(ctx, g):
        x, weight, targets, lse = ctx.saved_tensors
        N, d = x.shape
        chunk = ctx.chunk_size
        wf = weight.float()
        gx = torch.empty_like(x)
        gW = torch.zeros(weight.shape[0], d, dtype=torch.float32, device=x.device)
        scale = float(g) / N   # forward 返回 mean，这里补 1/N
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            logits = (x[s:e] @ weight.t()).float()
            p = torch.softmax(logits, dim=-1)
            neg_one = p.new_full((e - s, 1), -1.0)
            p.scatter_add_(1, targets[s:e, None], neg_one)   # p - onehot(target)
            gx[s:e] = ((p @ wf) * scale).to(x.dtype)
            gW += (p.t() @ x[s:e].float()) * scale
        return gx, gW.to(weight.dtype), None, None
'''
NEW_HEAD = '''    @staticmethod
    def backward(ctx, g):
        x, weight, targets, lse = ctx.saved_tensors
        N, d = x.shape
        scale = float(g) / N   # forward 返回 mean，这里补 1/N
        if _CE_BF16_BWD:
            # v5.3-CEB（2026-12-05）：两个大矩阵乘在 bf16 下做（与模型其余各层的梯度同一精度制度），块放大到
            #   _CE_BWD_CHUNK，权重梯度各块先各自算出、最后只累加一次；logits 的重算不变。默认关闭。
            wb = weight.to(x.dtype)
            gx = torch.empty_like(x)
            parts = []
            for s in range(0, N, _CE_BWD_CHUNK):
                e = min(s + _CE_BWD_CHUNK, N)
                logits = (x[s:e] @ weight.t()).float()
                p = torch.softmax(logits, dim=-1)
                p.scatter_add_(1, targets[s:e, None], p.new_full((e - s, 1), -1.0))   # p - onehot(target)
                pb = p.to(x.dtype)
                gx[s:e] = (pb @ wb) * scale
                parts.append((pb.t() @ x[s:e]).float())
            gW = torch.stack(parts).sum(0) if parts else weight.new_zeros(weight.shape, dtype=torch.float32)
            gW = gW * scale
            return gx, gW.to(weight.dtype), None, None
        chunk = ctx.chunk_size
        wf = weight.float()
        gx = torch.empty_like(x)
        gW = torch.zeros(weight.shape[0], d, dtype=torch.float32, device=x.device)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            logits = (x[s:e] @ weight.t()).float()
            p = torch.softmax(logits, dim=-1)
            neg_one = p.new_full((e - s, 1), -1.0)
            p.scatter_add_(1, targets[s:e, None], neg_one)   # p - onehot(target)
            gx[s:e] = ((p @ wf) * scale).to(x.dtype)
            gW += (p.t() @ x[s:e].float()) * scale
        return gx, gW.to(weight.dtype), None, None
'''
OLD_CLS = 'class FusedCrossEntropy(torch.autograd.Function):\n'
NEW_CLS = '''# v5.3-CEB：交叉熵反向的 bf16 路径（默认关闭 = 与此前全部 run 逐位一致）。见 patch_ce_bwd.py。
_CE_BF16_BWD = os.environ.get('OPENASH_CE_BF16_BWD', '0') == '1'
_CE_BWD_CHUNK = int(os.environ.get('OPENASH_CE_BWD_CHUNK', '1024'))


class FusedCrossEntropy(torch.autograd.Function):
'''
OLD_IMP = 'import time\nimport math\nimport contextlib\n'
NEW_IMP = 'import time\nimport math\nimport contextlib\nimport os\n'

if '_CE_BF16_BWD' in src:
    print('already patched (v5.3-CEB present) - nothing to do')
    sys.exit(0)
assert src.count(OLD_HEAD) == 1, 'backward() text not found exactly once'
assert src.count(OLD_CLS) == 1, 'class line not found exactly once'
assert src.count(OLD_IMP) == 1, 'import block not found exactly once'
src = src.replace(OLD_IMP, NEW_IMP).replace(OLD_CLS, NEW_CLS).replace(OLD_HEAD, NEW_HEAD)
open(p, 'wb').write(src.replace('\n', nl).encode('utf-8'))
print('patched open_ash_v3.py: v5.3-CEB (default off; OPENASH_CE_BF16_BWD=1 enables, OPENASH_CE_BWD_CHUNK default 1024)')
