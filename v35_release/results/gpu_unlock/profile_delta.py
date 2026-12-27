# -*- coding: utf-8 -*-
"""profile_delta.py (temp) - per-kernel GPU time per training step, locked vs unlocked, from the two profile pairs.
Prints the kernels that changed and the category totals for both states (writes profile_delta.txt)."""
import collections
import json
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')
R = '/mnt/f/nvuu_kit/ab'
CATS = [
    ('tensor GEMM (cuBLAS)', r'gemm|xmma|cutlass|nvjet|s168|cublas|ampere_|sm89|sm90'),
    ('custom Triton kernels', r'_kernel'),
    ('norm', r'layer_norm|softmax|l2norm'),
    ('optimizer', r'foreach|multi_tensor|FusedOpti'),
    ('elementwise / copy / index', r'.*'),
]


def cat(k):
    for name, pat in CATS:
        if re.search(pat, k, re.I):
            return name
    return 'other'


def per_step(state, steps=200):
    a = {r['kernel']: r for r in json.load(open(R + '/kernels_A_%s.json' % state))['rows']}
    b = {r['kernel']: r for r in json.load(open(R + '/kernels_B_%s.json' % state))['rows']}
    out = {}
    for k, r in b.items():
        ra = a.get(k, {'us_total': 0})
        out[k] = (r['us_total'] - ra['us_total']) / steps
    return out


L, U = per_step('locked'), per_step('unlocked425')
short = lambda k: re.sub(r'void |at::native::|\(.*$', '', k)[:86]
print('=== GPU kernel time per training step: locked (292.6 ms/step) vs unlocked 425 W (280.5 ms/step) ===')
print('--- by category ---')
tot = {'locked': collections.defaultdict(float), 'unlocked': collections.defaultdict(float)}
for k in set(L) | set(U):
    tot['locked'][cat(k)] += L.get(k, 0)
    tot['unlocked'][cat(k)] += U.get(k, 0)
for c in sorted(tot['locked'], key=lambda c: -tot['locked'][c]):
    l_, u_ = tot['locked'][c], tot['unlocked'][c]
    print('  %-30s locked %6.1f ms | unlocked %6.1f ms | delta %+6.1f ms (%+.1f%%)' % (c, l_ / 1e3, u_ / 1e3, (u_ - l_) / 1e3, (u_ / l_ - 1) * 100 if l_ else 0))
lall, uall = sum(tot['locked'].values()), sum(tot['unlocked'].values())
print('  %-30s locked %6.1f ms | unlocked %6.1f ms | delta %+6.1f ms (%+.1f%%)' % ('ALL kernels', lall / 1e3, uall / 1e3, (uall - lall) / 1e3, (uall / lall - 1) * 100))
print('--- kernels whose per-step time moved by more than 0.3 ms ---')
rows = [(U.get(k, 0) - L.get(k, 0), k) for k in set(L) | set(U) if abs(U.get(k, 0) - L.get(k, 0)) > 300]
for d, k in sorted(rows):
    l_, u_ = L.get(k, 0), U.get(k, 0)
    print('  %-30s locked %6.2f ms | unlocked %6.2f ms | delta %+6.2f ms (%+.0f%%)  %s' % (cat(k), l_ / 1e3, u_ / 1e3, d / 1e3, (u_ / l_ - 1) * 100 if l_ else 0, short(k)))
gemm_l = sum(v for k, v in L.items() if cat(k) == 'tensor GEMM (cuBLAS)')
gemm_u = sum(v for k, v in U.items() if cat(k) == 'tensor GEMM (cuBLAS)')
print('--- GEMM kernels only, sorted by locked time (per step) ---')
for k, v in sorted(((k, v) for k, v in L.items() if cat(k) == 'tensor GEMM (cuBLAS)'), key=lambda kv: -kv[1])[:14]:
    u_ = U.get(k, 0)
    print('  locked %6.2f ms | unlocked %6.2f ms | delta %+6.2f ms (%+.0f%%)  %s' % (v / 1e3, u_ / 1e3, (u_ - v) / 1e3, (u_ / v - 1) * 100 if v else 0, short(k)))
print('  GEMM total: locked %.1f ms -> unlocked %.1f ms (%+.1f%%)' % (gemm_l / 1e3, gemm_u / 1e3, (gemm_u / gemm_l - 1) * 100))
