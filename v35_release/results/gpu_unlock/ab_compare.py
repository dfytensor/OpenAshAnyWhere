# -*- coding: utf-8 -*-
"""ab_compare.py (temp) - mechanical read-out of the GPU-unlock A/B runs written by unlock_ab.sh.

Pre-registered rules (written before any result existed):
  EQUIVALENT : for BOTH the end-of-run weights (max |delta| over every float tensor of resume.pt) and the final
               val384, the largest cross-group difference must be <= 2 x the largest within-group difference
               + floor (weights 1e-6, val384 = the 1e-5 logging resolution).
  SPEEDUP    : median steady-state ms/step of the locked runs / median of the unlocked group
               (steady state = between the step-500 record and the last record, cumulative averages differenced).
  ADOPT      : decided outside this script, by the pre-registered adoption rule in PRE_REGISTRATION.md.

Run inside WSL with the repo venv:
  wsl_venv/bin/python ab_compare.py --root /mnt/f/nvuu_kit/ab --locked locked1,locked2,locked3 --unlocked 425=unlocked425_1,unlocked425_2 [--unlocked 530=...]
"""
import argparse
import csv
import hashlib
import json
import os
import statistics
import sys

import torch

sys.stdout.reconfigure(encoding='utf-8')
ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--locked', required=True, help='comma list of labels')
ap.add_argument('--unlocked', action='append', default=[], help='GROUP=label,label (repeatable)')
a = ap.parse_args()
locked = a.locked.split(',')
groups = []
for g in a.unlocked:
    name, labels = g.split('=')
    groups.append((name, labels.split(',')))
labels = locked + [l for _, ls in groups for l in ls]


def load_run(label):
    d = os.path.join(a.root, label)
    recs = []
    p = os.path.join(d, 'log.jsonl')
    if os.path.exists(p):
        for line in open(p, encoding='utf-8'):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    pass
    prog = [r for r in recs if 'loss' in r and 'ms_step' in r]
    ev = [r for r in recs if 'val384' in r]
    run = {'label': label, 'dir': d, 'n': len(recs),
           'done': any(r.get('msg') == 'done' for r in recs),
           'origin': next((r.get('from_step') for r in recs if r.get('msg') in ('resumed', 'continued')), None),
           'val384': ev[-1]['val384'] if ev else None,
           'loss': {r['step']: r['loss'] for r in prog}, 'ms': None, 'win': None}
    if len(prog) >= 2:
        s2, m2 = prog[-1]['step'], prog[-1]['ms_step']
        cands = [(r['step'], r['ms_step']) for r in prog[:-1] if s2 - r['step'] >= 300]
        if cands:
            s1, m1 = max(cands)
            run['ms'] = (m2 * s2 - m1 * s1) / (s2 - s1)
            run['win'] = (s1, s2)
    pw, tp, cl, thr = [], [], [], {}
    pc = os.path.join(d, 'power.csv')
    if os.path.exists(pc):
        for row in csv.reader(open(pc, encoding='utf-8', errors='replace')):
            if len(row) < 7:
                continue
            try:
                w, t, c = float(row[1]), float(row[2]), float(row[3])
            except ValueError:
                continue
            if w >= 200:                                  # training window only (GPU idle draws far less)
                pw.append(w); tp.append(t); cl.append(c)
                thr[row[6].strip()] = thr.get(row[6].strip(), 0) + 1
    run['power'] = (statistics.mean(pw), max(tp), statistics.mean(cl), len(pw)) if pw else None
    run['throttle'] = sorted(thr.items(), key=lambda kv: -kv[1])[:3]
    gb = os.path.join(d, 'gpu_before.txt')
    run['pl'] = open(gb, encoding='utf-8', errors='replace').read().split('\n')[1].strip() if os.path.exists(gb) else '?'
    return run


def tensor_table(path):
    """path -> (sha256 of the raw bytes, tensor ref) for every tensor in the checkpoint (single pass, mmap)."""
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    out = {}

    def walk(o, pre):
        if isinstance(o, torch.Tensor):
            b = o.detach().contiguous().reshape(-1)
            raw = b.view(torch.uint8).numpy().tobytes() if b.numel() else b''
            out[pre] = (hashlib.sha256(raw).hexdigest(), o)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, pre + '/' + str(k))
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, pre + '/%d' % i)

    walk(ck, '')
    return out


def pair(A, B):
    ha, hb = A['tensors'], B['tensors']
    keys = [k for k in ha if k in hb]
    diff = [k for k in keys if ha[k][0] != hb[k][0]]
    m, worst = 0.0, ''
    for k in diff:
        ta, tb = ha[k][1], hb[k][1]
        if not (ta.is_floating_point() and tb.is_floating_point()) or ta.shape != tb.shape:
            continue
        try:
            d = (ta.float() - tb.float()).abs().max().item()
        except RuntimeError:
            continue
        if d > m:
            m, worst = d, k
    return {'n': len(keys), 'same': len(keys) - len(diff), 'diff': len(diff), 'max_abs': m, 'worst': worst,
            'only': len(set(ha) ^ set(hb))}


R = {}
print('=== runs ===')
print('%-16s %5s %-10s %-8s %9s %-24s %-22s' % ('label', 'done', 'PL', 'origin', 'ms/step', 'val384 / loss@500 / @end', 'power W mean / T max / clk'))
for l in labels:
    r = load_run(l)
    ck = os.path.join(r['dir'], 'resume.pt')
    if r['done'] and os.path.exists(ck):
        print('  hashing %s ...' % l)
        r['tensors'] = tensor_table(ck)
    else:
        r['tensors'] = None
    R[l] = r
    last = max(r['loss']) if r['loss'] else None
    pw = ('%.0f / %.0f / %.0f' % r['power'][:3]) if r['power'] else '-'
    print('%-16s %5s %-10s %-8s %9s %-24s %-22s' % (
        l, r['done'], r['pl'].split()[0] if r['pl'] != '?' else '?', r['origin'],
        ('%.1f' % r['ms']) if r['ms'] else '-', '%s / %s / %s' % (r['val384'], r['loss'].get(500), r['loss'].get(last)), pw))
    print('      throttle samples (training window): %s' % (r['throttle'] or 'n/a'))


def pairs(xs, ys):
    out = []
    for x in xs:
        for y in ys:
            if x == y or R[x]['tensors'] is None or R[y]['tensors'] is None:
                continue
            print('  comparing %s vs %s ...' % (x, y))
            p = pair(R[x], R[y])
            p['dv'] = abs(R[x]['val384'] - R[y]['val384']) if (R[x]['val384'] is not None and R[y]['val384'] is not None) else None
            p['x'], p['y'] = x, y
            out.append(p)
    return out


print('=== within-group pairs ===')
within = pairs(locked, locked)
for _, ls in groups:
    within += pairs(ls, ls)
cross = []
print('=== cross pairs (locked vs unlocked) ===')
for _, ls in groups:
    cross += pairs(locked, ls)


def show(ps):
    for p in ps:
        print('  %-14s vs %-14s tensors %d (identical %d, differing %d, only-one-side %d) | max|d| %.3e (%s) | dval384 %s' % (
            p['x'], p['y'], p['n'], p['same'], p['diff'], p['only'], p['max_abs'], (p['worst'] or '-')[:40],
            ('%.1e' % p['dv']) if p['dv'] is not None else '-'))


show(within)
show(cross)
E_w = max((p['max_abs'] for p in within), default=0.0)
C_w = max((p['max_abs'] for p in cross), default=0.0)
E_v = max((p['dv'] for p in within if p['dv'] is not None), default=0.0)
C_v = max((p['dv'] for p in cross if p['dv'] is not None), default=0.0)
print('=== verdict (pre-registered) ===')
ok_w = C_w <= 2 * E_w + 1e-6
ok_v = C_v <= 2 * E_v + 1e-5
print('weights : within-group max %.3e | cross-group max %.3e | %s' % (E_w, C_w, 'PASS' if ok_w else 'FAIL'))
print('val384  : within-group max %.3e | cross-group max %.3e | %s' % (E_v, C_v, 'PASS' if ok_v else 'FAIL'))
print('EQUIVALENT: %s' % ('YES' if (ok_w and ok_v and cross) else 'NO'))
lm = [R[x]['ms'] for x in locked if R[x]['ms']]
for name, ls in groups:
    um = [R[x]['ms'] for x in ls if R[x]['ms']]
    if lm and um:
        print('SPEEDUP[%s]: %.3f  (locked median %.1f ms/step, unlocked median %.1f ms/step; spread locked %s, unlocked %s)' % (
            name, statistics.median(lm) / statistics.median(um), statistics.median(lm), statistics.median(um),
            ['%.1f' % v for v in lm], ['%.1f' % v for v in um]))
