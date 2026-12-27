# -*- coding: utf-8 -*-
"""profile_step.py (temp) - where does one UFW-DS40 training step's GPU time go?
Runs the real training script (train_ufw.py via runpy, the same arguments as unlock_ab.sh, from scratch) under torch.profiler
(CUDA kernels only) for N steps, and dumps the per-kernel CUDA time table as JSON. Run it twice with different N (A, B):
(B - A) / (N_B - N_A) = per-step kernel time, with the one-time parts (init, the end-of-run eval, the resume save) cancelled out.
usage (inside WSL, repo venv, cwd = repo): wsl_venv/bin/python profile_step.py <label> <steps> [lock|unlocked]
"""
import collections
import json
import os
import runpy
import sys

import torch
from torch.profiler import ProfilerActivity, profile

label = sys.argv[1] if len(sys.argv) > 1 else 'A'
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
OUT = '/mnt/f/nvuu_kit/ab/profile_%s' % label
os.makedirs(OUT, exist_ok=True)
os.chdir('/mnt/f/OpenASH2605')
sys.path.insert(0, os.getcwd())
sys.argv = ['train_ufw.py', '--model', 'pkm', '--num_layers', '10', '--pkm_layers', '3,5,7,9', '--pkm_side', '512', '--pkm_dv', '512',
            '--pkm_k', '8', '--pkm_shrink', '1504', '--pkm_opt_dtype', 'bf16', '--lr_pkm', '1e-3',
            '--train_parts', '19,21-40', '--val_part', '10', '--steps', '971858', '--snapshot_every', '100000',
            '--lr', '3e-4', '--warmup', '2000', '--min_frac', '0.1', '--batch_size', '32', '--seq_len', '384',
            '--eval_every', '5000', '--full_every', '25000', '--save_every', '10000', '--val_windows', '1024',
            '--init_seed', '2024', '--span_seed', '23', '--stop_after', str(n), '--fresh', '--out', OUT]
code = 0
try:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        runpy.run_path('train_ufw.py', run_name='__main__')
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 1
rows = []
tot = 0
for ev in prof.key_averages():
    t = getattr(ev, 'device_time_total', 0) or getattr(ev, 'cuda_time_total', 0)
    if t and t > 0:
        tot += t
        rows.append({'kernel': ev.key[:160], 'count': ev.count, 'us_total': round(t, 1)})
rows.sort(key=lambda r: -r['us_total'])
json.dump({'label': label, 'steps': n, 'exit': code, 'total_kernel_us': round(tot, 1), 'rows': rows},
          open(os.path.join(OUT, 'kernels.json'), 'w'), indent=0)
print('profile %s: %d steps, exit %d, kernel entries %d, total kernel time %.1f s' % (label, n, code, len(rows), tot / 1e6))
for r in rows[:25]:
    print('  %10.1f ms  %7d calls  %s' % (r['us_total'] / 1e3, r['count'], r['kernel'][:110]))
