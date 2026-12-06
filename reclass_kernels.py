# -*- coding: utf-8 -*-
"""reclass_kernels.py — 离线重分类 profile_state_cost_kernels_<模型>.tsv（不占 GPU）。
   profile_state_cost.py 里第一版的规则漏了 prepare_wy_repr_bwd_kernel，并把 Optimizer.step 的算子行当成 kernel 重复计了一次；
   这里按 kernel 名重新归类，并去掉那一行。输出各模型一步里每类 kernel 的毫秒、占比与发射次数。"""
import collections
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def classify(k):
    s = k.lower()
    if s.startswith('optimizer.step'):
        return '(去掉) Optimizer.step 算子行'
    if s.startswith(('chunk_', 'l2norm', 'recompute_w_u', 'prepare_wy_repr', 'solve_tril', 'wy_fast',
                     'fused_recurrent', 'recompute_fused')):
        return 'FLA 状态内核'
    if s.startswith('_decay') or s.startswith('_scan'):
        return '我方 Triton：衰减最大值扫描'
    if s.startswith(('_gen', '_cm')):
        return '我方 Triton：恒等式多项式混合'
    if s.startswith('_pack'):
        return '我方 Triton：FLA 输入打包'
    if s.startswith(('_rms', '_norm', '_gate')):
        return '我方 Triton：归一化 / 输出门'
    if s.startswith('_swiglu'):
        return '我方 Triton：FFN 激活'
    if s.startswith('_'):
        return '我方 Triton：其他'
    if 'multi_tensor_apply' in s or 'fused_adam' in s:
        return '优化器 / 梯度裁剪'
    if 'simt_sgemm' in s or 'sgemm_' in s or 's1688gemm' in s and 'bf16' not in s:
        return '矩阵乘 fp32（无 Tensor Core）'
    if any(t in s for t in ('gemm', 'cutlass', 'nvjet', 'cublas', 'tgv', 'wgmma', 'splitkreduce', 'gemv')):
        return '矩阵乘 bf16（Tensor Core）'
    if 'cross_entropy' in s or 'softmax' in s:
        return '交叉熵'
    if 'conv' in s or 'cudnn' in s:
        return '卷积'
    if 'layer_norm' in s or 'swiglu' in s:
        return 'FLA 官方层的归一化 / 激活'
    if 'reduce' in s or 'norm' in s or 'cumsum' in s:
        return '归约 / 归一化'
    if 'memcpy' in s or 'memset' in s:
        return '拷贝 / 清零'
    if 'radixsort' in s or 'cub' in s:
        return '排序'
    if 'index' in s or 'embedding' in s:
        return '嵌入 / 查表'
    if 'catarray' in s:
        return '拼接'
    if 'elementwise' in s or 'copy' in s or 'fill' in s or 'functor' in s:
        return '逐元素'
    return '其他'


for key, wall in (('gdn', 128.9), ('dmk', 342.0)):
    rows = []
    with open(r'F:\OpenASH2605\profile_state_cost_kernels_%s.tsv' % key, encoding='utf-8') as f:
        next(f)
        for line in f:
            ms, calls, name = line.rstrip('\n').split('\t', 2)
            rows.append((float(ms), float(calls), name))
    cls, cnt = collections.OrderedDict(), collections.Counter()
    tot = dropped = launches = 0.0
    for ms, calls, name in rows:
        c = classify(name)
        if c.startswith('(去掉)'):
            dropped += ms
            continue
        cls[c] = cls.get(c, 0.0) + ms
        cnt[c] += calls
        tot += ms
        launches += calls
    print('=== %s：墙钟 %.1f ms | kernel 合计 %.1f ms（忙碌 %.0f%%）| 发射 %.0f 次 | 去掉的算子行 %.1f ms ===' % (
        key, wall, tot, tot / wall * 100, launches, dropped))
    for c, ms in sorted(cls.items(), key=lambda x: -x[1]):
        print('  %-30s %7.1f ms  %5.1f%%  发射 %5.0f' % (c, ms, ms / wall * 100, cnt[c]))
    other = [(ms, name) for ms, calls, name in rows if classify(name) == '其他']
    if other:
        print('  未归类（按时间）: ' + ' | '.join('%.2f %s' % (ms, name[:60]) for ms, name in other[:12]))
    fla = sorted(((ms, calls, name) for ms, calls, name in rows if classify(name) == 'FLA 状态内核'), reverse=True)
    print('  FLA 状态内核明细: ' + ' | '.join('%.2f×%d %s' % (ms, calls, name.replace('_kernel', '')[:34]) for ms, calls, name in fla))
    print()
