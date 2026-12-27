# -*- coding: utf-8 -*-
"""profile_diff.py (temp) - per-training-step GPU kernel time = (profile_B - profile_A) / (steps_B - steps_A), aggregated by category.
usage (inside WSL, repo venv): wsl_venv/bin/python profile_diff.py <step_ms_unlocked_or_locked>
"""
import collections
import json
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')
R = '/mnt/f/nvuu_kit/ab'
step_ms = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
state = sys.argv[2] if len(sys.argv) > 2 else ''
if state:
    A = json.load(open(R + '/kernels_A_%s.json' % state))
    B = json.load(open(R + '/kernels_B_%s.json' % state))
else:
    A = json.load(open(R + '/profile_A/kernels.json'))
    B = json.load(open(R + '/profile_B/kernels.json'))
a = {r['kernel']: r for r in A['rows']}
b = {r['kernel']: r for r in B['rows']}
ds = B['steps'] - A['steps']
per = []
for k, r in b.items():
    ra = a.get(k, {'us_total': 0, 'count': 0})
    per.append({'kernel': k, 'us': (r['us_total'] - ra['us_total']) / ds, 'calls': (r['count'] - ra['count']) / ds})
per.sort(key=lambda x: -x['us'])
CATS = [
    ('tensor GEMM / conv (cuBLAS, cuDNN)', r'gemm|xmma|cutlass|nvjet|s168|cublas|ampere_|sm89|sm90|hgemm|bgemm|sgemm|fprop|wgrad|dgrad|implicit|winograd|cudnn|tensorop|\bfma\b|hgmma|qgmma|wgmma'),
    ('norm / softmax / pooling (cuDNN-style)', r'layer_norm|softmax|pool|batch_norm|instance_norm|group_norm|dropout'),
    ('optimizer (foreach / multi-tensor)', r'foreach|multi_tensor|adam|fused_adam|clip'),
    ('elementwise / reduce / copy / index', r'elementwise|vectorized|reduce_kernel|index|copy|cat_|fill|triu|mask|scatter|gather|sort|arange|where|clamp|rsqrt|sum_|mean_|amax|max_|sqrt|mul|add|sub|div|cast|flip|nonzero|cumsum|repeat|transpose|contiguous|flatten|tril|permute|pad|embed|bincount|histogram|record_stream|memcpy|memset'),
]
def cat(k):
    for name, pat in CATS:
        if re.search(pat, k, re.I):
            return name
    return 'custom / Triton kernels (named)'
tot = sum(p['us'] for p in per)
bycat = collections.defaultdict(float)
calls = collections.defaultdict(float)
for p in per:
    bycat[cat(p['kernel'])] += p['us']
    calls[cat(p['kernel'])] += p['calls']
print('per-step GPU kernel time: %.1f ms in %.0f kernel launches | measured steady step time: %.1f ms -> GPU busy %.0f%%, idle (launch gaps / CPU) %.0f%%' % (
    tot / 1e3, sum(p['calls'] for p in per), step_ms, 100 * tot / 1e3 / step_ms if step_ms else 0, 100 * (1 - tot / 1e3 / step_ms) if step_ms else 0))
print('=== by category (per step) ===')
for c, us in sorted(bycat.items(), key=lambda kv: -kv[1]):
    print('  %7.1f ms  %5.1f%% of kernel time  %6.0f calls  %s' % (us / 1e3, 100 * us / tot if tot else 0, calls[c], c))
print('=== top 45 kernels (per step) ===')
for p in per[:45]:
    print('  %7.2f ms  %5.0f calls  [%s]  %s' % (p['us'] / 1e3, p['calls'], cat(p['kernel'])[:18], p['kernel'][:120]))
neg = [p for p in per if p['us'] < -50]
if neg:
    print('=== kernels with NEGATIVE per-step time (one-time work that landed in A only) ===')
    for p in neg[:10]:
        print('  %7.2f ms  %5.0f calls  %s' % (p['us'] / 1e3, p['calls'], p['kernel'][:100]))
