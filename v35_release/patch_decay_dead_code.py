# -*- coding: utf-8 -*-
"""patch_decay_dead_code.py — 一次性补丁：去掉 triton_ops.DecayScanFn.forward 末尾那串算完即丢的「反向系数」。
   v3.5 起反向自己从 (c, e, state, v, b) 重算系数，forward 里的 rp / xwin / mx / rho / kap / kapx 没有被保存也没有被返回。
   按行号删，删之前核对首尾行的内容；只跑一次。"""
import sys

p = r'F:\OpenASH2605\triton_ops.py'
src = open(p, encoding='utf-8').read()
nl = '\r\n' if '\r\n' in src else '\n'
L = src.split(nl)
# 定位：forward 里 "vv = v.float().view(1, DH, 1, H)" 第一次出现在 "class DecayScanFn" 之后
i_cls = next(i for i, s in enumerate(L) if s.startswith('    class DecayScanFn('))
i0 = next(i for i in range(i_cls, len(L)) if L[i].strip() == 'run = ec[:, :, -1:]') + 1      # torch 回退分支的最后一行之后
i1 = next(i for i in range(i0, len(L)) if 'kapx = ((1.0 - xwin) * g * sig * cf).contiguous()' in L[i])
i2 = next(i for i in range(i_cls, len(L)) if 'ctx.save_for_backward(c, e, state, v, b)' in L[i])
assert i2 == i1 + 1, (i1, i2)
assert i2 == i1 + 1, (i1, i2)
blk = L[i0:i1 + 1]
assert all((not s.strip()) or s.startswith('            ') for s in blk), 'unexpected indentation: %r' % [s for s in blk if s.strip() and not s.startswith('            ')][:2]
assert not any('ctx.' in s or 'return' in s for s in blk)
new = [
    '            # v5.6（2026-12-07）：这里原有一串「反向系数」的 torch 计算（rp / xwin / mx / rho / kap / kapx，约 11 个逐元素 kernel）。',
    '            #   v3.5 起反向不再使用它们（backward 自己从保存的 c / e / state / v / b 重算），它们算完即丢。实测每步约 6 ms，删除。',
    '            #   输出与保存的张量不变，所以各配置下数值逐位不变（hash_fused_step.py 验证）。',
]
L[i0:i1 + 1] = new
open(p, 'w', encoding='utf-8', newline='').write('\n'.join(s.rstrip('\r') for s in L))
print('removed %d lines (1-based %d-%d), inserted %d comment lines; eol=%s' % (len(blk), i0 + 1, i1 + 1, len(new), repr(nl)))
for s in blk[:3] + blk[-2:]:
    print('   -', s.strip()[:100])
