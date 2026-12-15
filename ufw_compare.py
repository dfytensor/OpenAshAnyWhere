# -*- coding: utf-8 -*-
"""ufw_compare.py — 两条 UFW 长跑的配对读数（同数据顺序、同学习率计划的相同步数上逐点对比）。
用法：python ufw_compare.py <dirA> <dirB> [--label_a A] [--label_b B] [--out paired.out]
  读两边的 log.jsonl：进度、@384 快评曲线配对表、完整评测点配对表（三长度 ppl、召回均值、PKM 键健康度）。
  只做读数，不做判定；判定脚本各自预注册（verdict_ufw1.py / verdict_dense_ctrl.py 等）。
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load(d):
    return [json.loads(l_) for l_ in open(os.path.join(d, 'log.jsonl'), encoding='utf-8') if l_.strip()]


def rec_mean(r):
    rc = r.get('recall') or {}
    return sum(rc.values()) / len(rc) if rc else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir_a')
    ap.add_argument('dir_b')
    ap.add_argument('--label_a', default='A')
    ap.add_argument('--label_b', default='B')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    A, B = load(a.dir_a), load(a.dir_b)
    qa = {r['step']: r for r in A if 'ppl384' in r and not r.get('full')}
    qb = {r['step']: r for r in B if 'ppl384' in r and not r.get('full')}
    fa = {r['step']: r for r in A if r.get('full')}
    fb = {r['step']: r for r in B if r.get('full')}
    lines = []

    def p(s=''):
        lines.append(s)

    for name, recs, lab in ((a.dir_a, A, a.label_a), (a.dir_b, B, a.label_b)):
        mdl = next((r for r in recs if r.get('msg') == 'model'), {})
        prog = [r for r in recs if 'ms_step' in r]
        last = prog[-1] if prog else {}
        p('%s (%s): model %s | active %s | total %s | ffn_inter %s | last step %s | %.0f ms/step | %.0fk tok/s' % (
            name, lab, mdl.get('model'), f'{mdl.get("gpu_params", 0):,}', f'{mdl.get("total_params", 0):,}',
            mdl.get('ffn_inter'), f'{last.get("step", 0):,}', last.get('ms_step', 0), last.get('tok_s', 0) / 1e3))
    p()
    p('=== quick @384 ppl, paired (same LR schedule point) ===')
    p('%8s | %10s %10s | %9s' % ('step', a.label_a, a.label_b, '%s/%s-1' % (a.label_b, a.label_a)))
    for st in sorted(qb):
        if st in qa:
            p('%8s | %10.2f %10.2f | %+8.2f%%' % (f'{st:,}', qa[st]['ppl384'], qb[st]['ppl384'], (qb[st]['ppl384'] / qa[st]['ppl384'] - 1) * 100))
    p()
    p('=== full evals, paired ===')
    p('%8s | %-28s | %-28s | %7s %7s %7s | %9s %9s | %8s' % (
        'step', '%s 384/1024/2048' % a.label_a, '%s 384/1024/2048' % a.label_b, 'd384', 'd1024', 'd2048', 'rec ' + a.label_a, 'rec ' + a.label_b, 'drec'))
    for st in sorted(fb):
        if st in fa:
            x, y = fa[st], fb[st]
            ra, rb = rec_mean(x), rec_mean(y)
            p('%8s | %8.3f %8.3f %8.3f | %8.3f %8.3f %8.3f | %+6.2f%% %+6.2f%% %+6.2f%% | %+9.3f %+9.3f | %+8.3f' % (
                f'{st:,}', x['ppl384'], x['ppl1024'], x['ppl2048'], y['ppl384'], y['ppl1024'], y['ppl2048'],
                (y['ppl384'] / x['ppl384'] - 1) * 100, (y['ppl1024'] / x['ppl1024'] - 1) * 100, (y['ppl2048'] / x['ppl2048'] - 1) * 100, ra, rb, rb - ra))
    pk = [r for r in B if r.get('pkm')]
    if pk:
        r = pk[-1]
        p()
        p('=== %s PKM key health @ step %s ===' % (a.label_b, f'{r["step"]:,}'))
        for s in r['pkm']:
            p('  L%d | active_k %3d/%3d ent %.3f/%.3f | uniq %6d/%7d max_row %.4f | scale %s | out/h %.4f | ||Wo|| %.2f' % (
                s['layer'], s['active_k1'], s['active_k2'], s['ent_k1'], s['ent_k2'],
                s['uniq_rows'], s['total_lookups'], s['max_row_share'], s['scale'], s['out_h_rms'], s['wo_norm']))
    for name, recs, lab in ((a.dir_a, A, a.label_a), (a.dir_b, B, a.label_b)):
        for r in recs:
            if r.get('msg') in ('KILLED_BY_GATE',):
                p('NOTE %s: %s' % (lab, r))
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(txt + '\n')


if __name__ == '__main__':
    main()
