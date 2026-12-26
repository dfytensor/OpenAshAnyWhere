# -*- coding: utf-8 -*-
"""gate_summary.py (temp) - tabulate the gate test runs in E:\\OpenASH_loom\\_gate_* (written by gate_tests.sh)."""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
R = '/mnt/e/OpenASH_loom'


def load(name):
    p = os.path.join(R, name, 'log.jsonl')
    if not os.path.exists(p):
        return None
    recs = [json.loads(l_) for l_ in open(p, encoding='utf-8') if l_.strip()]
    return {'recs': recs, 'full': [r for r in recs if r.get('full')], 'loss': [r for r in recs if 'loss' in r],
            'data': next((r for r in recs if r.get('msg') == 'data'), {}), 'model': next((r for r in recs if r.get('msg') == 'model'), {}),
            'done': any(r.get('msg') == 'done' for r in recs), 'cont': next((r for r in recs if r.get('msg') == 'continued'), None),
            'resumed': [r for r in recs if r.get('msg') == 'resumed']}


runs = {k: load(k) for k in ('_gate_acc1', '_gate_acc2', '_gate_c0', '_gate_c1', '_gate_tgpu', '_gate_thm', '_gate_thost')}
ok = True
for k, r in runs.items():
    if r is None:
        print('%-12s MISSING' % k)
        ok = False
        continue
    f = r['full'][-1] if r['full'] else {}
    l0, l1 = (r['loss'][0], r['loss'][-1]) if r['loss'] else ({}, {})
    print('%-12s done %s | params %s | first loss %s | last loss %s @%s | ppl@384@%s %s | vram %s GB' % (
        k, r['done'], r['model'].get('gpu_params'), l0.get('loss'), l1.get('loss'), l1.get('step'), f.get('step'), f.get('ppl384'), f.get('vram_gb')))
a1, a2 = runs['_gate_acc1'], runs['_gate_acc2']
if a1 and a2 and a1['full'] and a2['full']:
    p1, p2 = a1['full'][-1], a2['full'][-1]
    d = (p2['ppl384'] / p1['ppl384'] - 1.0) * 100.0
    print('\n[accum] ppl@384 at step 120: accum1 %.4f vs accum2 %.4f (%+.2f%%) | VRAM %.2f vs %.2f GB | ms/step %.0f vs %.0f' % (
        p1['ppl384'], p2['ppl384'], d, p1['vram_gb'], p2['vram_gb'], a1['loss'][-1]['ms_step'], a2['loss'][-1]['ms_step']))
    ok &= abs(d) < 3.0 and p2['vram_gb'] < p1['vram_gb']
c0, c1 = runs['_gate_c0'], runs['_gate_c1']
if c0 and c1:
    c = c1['cont']
    first = c1['loss'][0] if c1['loss'] else {}
    last0 = c0['loss'][-1] if c0['loss'] else {}
    print('\n[continue] record: %s' % json.dumps(c, ensure_ascii=False) if c else '\n[continue] NO "continued" RECORD')
    print('[continue] first logged step %s | lr %s (expected %.3g = 3e-4 / 2000) | loss %s | c0 last loss %s at step %s | new parts %s | done %s' % (
        first.get('step'), first.get('lr'), 1.5e-7, first.get('loss'), last0.get('loss'), last0.get('step'), c1['data'].get('train_parts'), c1['done']))
    if c:
        ok &= c['origin_step'] == 60 and first.get('step') == 61 and abs(first['lr'] - 1.5e-7) < 1e-9 and c1['done']
        ok &= c1['data'].get('train_parts') == [3, 4] and first.get('loss', 99) < last0.get('loss', 0) + 1.0
t = [runs[k] for k in ('_gate_tgpu', '_gate_thm', '_gate_thost')]
if all(x and x['full'] for x in t):
    ps = [x['full'][-1]['ppl384'] for x in t]
    print('\n[backends] ppl@384 at step 120: gpu %.4f | host_moments %.4f (%+.2f%%) | host %.4f (%+.2f%%) | VRAM %.2f / %.2f / %.2f GB | ms/step %.0f / %.0f / %.0f' % (
        ps[0], ps[1], (ps[1] / ps[0] - 1) * 100, ps[2], (ps[2] / ps[0] - 1) * 100, t[0]['full'][-1]['vram_gb'], t[1]['full'][-1]['vram_gb'], t[2]['full'][-1]['vram_gb'],
        t[0]['loss'][-1]['ms_step'], t[1]['loss'][-1]['ms_step'], t[2]['loss'][-1]['ms_step']))
    ok &= max(abs(p / ps[0] - 1.0) for p in ps) < 0.03 and all(x['done'] for x in t)
print('\nGATE: %s' % ('ALL CHECKS WITHIN TOLERANCE' if ok else 'SOMETHING IS OFF - inspect before relying on the wiring'))
