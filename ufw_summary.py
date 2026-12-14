# -*- coding: utf-8 -*-
"""ufw_summary.py — 读一条 UFW 长跑的 log.jsonl，打印进度、吞吐、预计完成时间，以及全部完整评测点
（tokens / ppl@384,1024,2048 / 五 gap 召回）与沿途的 @384 快评曲线。用法：python ufw_summary.py <out_dir>"""
import json
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
d = sys.argv[1]
recs = [json.loads(l_) for l_ in open(os.path.join(d, 'log.jsonl'), encoding='utf-8') if l_.strip()]
head = next((r for r in recs if r.get('msg') == 'data'), {})
mdl = next((r for r in recs if r.get('msg') == 'model'), {})
steps = head.get('steps')
print('run %s | model %s | gpu params %s | total params %s' % (os.path.basename(d), mdl.get('model'), f'{mdl.get("gpu_params", 0):,}', f'{mdl.get("total_params", 0):,}'))
print('data: train parts %s = %s tokens (%s windows) | val part %s | steps %s' % (
    head.get('train_parts'), f'{head.get("train_tokens", 0):,}', f'{head.get("train_windows", 0):,}', head.get('val_part'), steps))
prog = [r for r in recs if 'ms_step' in r]
if prog:
    last = prog[-1]
    el = last['t'] - prog[0]['t']
    print('progress: step %s / %s (%.1f%%) | %.0f ms/step | %.0fk tok/s | since first record %.1f h | remaining %.1f h' % (
        f'{last["step"]:,}', f'{steps:,}', 100 * last['step'] / max(1, steps), last['ms_step'], last['tok_s'] / 1e3, el / 3600,
        (steps - last['step']) * last['ms_step'] / 3.6e6))
full = [r for r in recs if r.get('full')]
print()
print('=== full evaluations (held-out part %s) ===' % head.get('val_part'))
print('%9s %11s | %8s %8s %8s | %7s | %s' % ('step', 'tokens', 'ppl@384', '@1024', '@2048', 'recall', 'gaps 32/64/128/256/384'))
for r in full:
    rc = r.get('recall') or {}
    mean = sum(rc.values()) / len(rc) if rc else float('nan')
    print('%9s %11s | %8.3f %8.3f %8.3f | %+7.3f | %s' % (
        f'{r["step"]:,}', f'{r["tokens"] / 1e9:.2f}B', r['ppl384'], r['ppl1024'], r['ppl2048'], mean,
        ' '.join('%+.3f' % rc.get(str(g), float('nan')) for g in (32, 64, 128, 256, 384))))
quick = [r for r in recs if 'ppl384' in r and not r.get('full')]
if quick:
    print()
    print('=== quick @384 ppl along the run (every %s steps) ===' % (quick[1]['step'] - quick[0]['step'] if len(quick) > 1 else '?'))
    for i in range(0, len(quick), max(1, len(quick) // 24)):
        r = quick[i]
        print('  step %8s  %6.2f  %s' % (f'{r["step"]:,}', r['ppl384'], time.strftime('%m-%d %H:%M', time.localtime(r['t']))))
    r = quick[-1]
    if quick[i] is not r:
        print('  step %8s  %6.2f  %s' % (f'{r["step"]:,}', r['ppl384'], time.strftime('%m-%d %H:%M', time.localtime(r['t']))))
if full:
    last = full[-1]
    print()
    print('last full: %.2fB tokens | ppl %.3f / %.3f / %.3f | ms/step %.0f | peak VRAM %.2f GB' % (
        last['tokens'] / 1e9, last['ppl384'], last['ppl1024'], last['ppl2048'],
        next((p['ms_step'] for p in reversed(prog)), float('nan')), last.get('vram_gb', float('nan'))))
killed = [r for r in recs if r.get('msg') == 'KILLED_BY_GATE']
if killed:
    print('KILLED BY GATE:', killed[-1])
pkm_recs = [r for r in recs if r.get('pkm')]
if pkm_recs:
    last_p = pkm_recs[-1]
    print()
    print('=== last PKM stats (step %s) ===' % f'{last_p["step"]:,}')
    for s in last_p['pkm']:
        print('  L%d | active_k %3d/%3d ent %.3f/%.3f | uniq %6d/%6d max_row %.4f | scale %s | out/h %.4f | ||Wo|| %.3f' % (
            s['layer'], s['active_k1'], s['active_k2'], s['ent_k1'], s['ent_k2'],
            s['uniq_rows'], s['total_lookups'], s['max_row_share'], s['scale'], s['out_h_rms'], s['wo_norm']))
