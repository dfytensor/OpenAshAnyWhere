# -*- coding: utf-8 -*-
"""ufw_ladder.py — 「盘上容量的规模效应」读数：各档 PKM 表大小相对稠密基线 A 的改善，按值参数个数排序。

用法：python ufw_ladder.py [--ref /mnt/e/OpenASH_loom/ufw_a] [--runs ufw_s256 ufw_c ufw_c2 ufw_b640 ufw_b800] [--out ufw_ladder.out]
  已完赛的臂（log.jsonl 里有与 A 终点同步的完整评测）给终点读数；未完赛的臂标「进行中」并给最新同步读数。
预注册的分步判据（逐条机械判定，线值来自各臂的预注册，不在此处改）：
  S256：D = gain(C) − gain(S256)   ≥ 1.5 → 表大小有用、未饱和；< 1.0 → 饱和；其间 → 中间带
  B640：E = gain(B640) − gain(C)   ≤ −0.4 → 更大一档更好；≥ 0 → 未变好；其间 → 读不出
  B800：E = gain(B800) − gain(C)   ≤ −0.8 → 再大一档更好；≥ 0 → 未变好；其间 → 读不出
  其中 gain(X) = (X 终点 ppl@384 / A 终点 ppl@384 − 1) × 100（负数为更好），单位百分点。
斜率：对已完赛且值参数 > 0 的臂做最小二乘 gain = a + b·log2(值参数)，b 即「每翻一倍多少个百分点」。
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = '/mnt/e/OpenASH_loom'


def load(d):
    p = os.path.join(d, 'log.jsonl')
    return [json.loads(l_) for l_ in open(p, encoding='utf-8') if l_.strip()] if os.path.exists(p) else None


def rec_mean(r):
    rc = r.get('recall') or {}
    return sum(rc.values()) / len(rc) if rc else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default=os.path.join(ROOT, 'ufw_a'))
    ap.add_argument('--runs', nargs='*', default=['ufw_s256', 'ufw_c', 'ufw_c2', 'ufw_b640', 'ufw_b800'])
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    lines = []

    def p(s=''):
        lines.append(s)

    A = load(a.ref)
    assert A, 'missing reference run ' + a.ref
    fa = {r['step']: r for r in A if r.get('full')}
    a_final_step = max(fa)
    af = fa[a_final_step]
    amdl = next(r for r in A if r.get('msg') == 'model')
    p('=== SSD-capacity scaling ladder (all gains vs dense GM-6 "A", paired on the same steps / data order) ===')
    p('A (%s): %s params | final step %s | ppl %.3f / %.3f / %.3f | recall mean %+.3f' % (
        os.path.basename(a.ref), f'{amdl["total_params"]:,}', f'{a_final_step:,}', af['ppl384'], af['ppl1024'], af['ppl2048'], rec_mean(af)))
    p()
    p('%-9s | %10s | %6s | %-7s | %17s | %7s %7s %7s | %7s | %8s | %s' % (
        'run', 'values', 'x_C', 'moments', 'status', 'gain384', 'g1024', 'g2048', 'gmean', 'd_recall', 'BPB'))
    res, prog = {}, {}
    for name in a.runs:
        recs = load(os.path.join(ROOT, name))
        if not recs:
            p('%-9s | (no log yet)' % name)
            continue
        mdl = next(r for r in recs if r.get('msg') == 'model')
        values = mdl['total_params'] - mdl['gpu_params']
        full = [r for r in recs if r.get('full')]
        bpb = ''
        bp = os.path.join('/mnt/f/OpenASH2605', 'bpb_%s.json' % name)
        if os.path.exists(bp):
            j = json.load(open(bp, encoding='utf-8'))
            for k, v in j.items():
                if 'minicpm' not in k.lower():
                    bpb = '%.4f' % v['bpb']
        if a_final_step in {r['step'] for r in full}:
            r = next(x for x in full if x['step'] == a_final_step)
            status = 'final'
        else:
            r = full[-1] if full else None
            status = 'running'
        if r is None:
            p('%-9s | %10s | %6s | %-7s | (no full eval yet)' % (name, f'{values:,}', '%.2f' % (values / 536870912.0), str(mdl.get('pkm_cfg', {}).get('opt_dtype', 'fp32'))))
            continue
        b = fa.get(r['step'])
        if b is None:
            p('%-9s | step %s not in reference' % (name, r['step']))
            continue
        g = [(r[kk] / b[kk] - 1.0) * 100 for kk in ('ppl384', 'ppl1024', 'ppl2048')]
        gm = sum(g) / 3.0
        dr = rec_mean(r) - rec_mean(b)
        p('%-9s | %10s | %6.2f | %-7s | %17s | %+7.2f%% %+7.2f%% %+7.2f%% | %+7.2f%% | %+8.3f | %s' % (
            name, f'{values:,}', values / 536870912.0, str(mdl.get('pkm_cfg', {}).get('opt_dtype', 'fp32')),
            ('%s@%s' % (status, f'{r["step"]:,}')) if status == 'running' else status, g[0], g[1], g[2], gm, dr, bpb))
        row = {'values': values, 'g384': g[0], 'gmean': gm, 'd_recall': dr, 'step': r['step'], 'bpb': bpb}
        (res if status == 'final' else prog)[name] = row
    p()
    p('=== pre-registered step criteria (final-step gains only; gain = signed ppl change, negative = better) ===')

    def crit(label, cond, txt):
        p('  %-44s %s  (%s)' % (label, 'PASS' if cond else 'FAIL', txt))

    if 'ufw_s256' in res and 'ufw_c' in res:
        # UFW-S256 的预注册用「改善量」之差（正数 = 大表更好）：D = 改善(C) − 改善(S256) = gain(S256) − gain(C)
        d = res['ufw_s256']['g384'] - res['ufw_c']['g384']
        cls = 'table size matters (not saturated)' if d >= 1.5 else ('saturated' if d < 1.0 else 'intermediate')
        crit('S256: D = improvement(C) - improvement(S256) >= 1.5', d >= 1.5, 'D = %.2f -> %s' % (d, cls))
    else:
        p('  S256: pending (need final S256 and C)')
    for nm, line in (('ufw_b640', -0.4), ('ufw_b800', -0.8)):
        if nm in res and 'ufw_c' in res:
            # UFW-B640 / B800 的预注册用带符号增益之差（负数 = 更好）：E = gain(X) − gain(C)
            e = res[nm]['g384'] - res['ufw_c']['g384']
            cls = 'bigger table is better' if e <= line else ('not better' if e >= 0 else 'inconclusive')
            crit('%s: E = gain(%s) - gain(C) <= %.1f' % (nm.upper(), nm.upper(), line), e <= line, 'E = %.2f -> %s' % (e, cls))
        else:
            p('  %s: pending' % nm.upper())
    pts = [(r['values'], r['g384'], n) for n, r in res.items() if r['values'] > 0]
    if len(pts) >= 2:
        import math
        sp = sorted(pts)
        xs = [math.log2(v) for v, _, _ in sp]
        ys = [g for _, g, _ in sp]
        n_ = len(xs)
        mx, my = sum(xs) / n_, sum(ys) / n_
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        p()
        p('=== log-linear fit over finished PKM arms: gain384 = a + b * log2(values) ===')
        p('  points: ' + ', '.join('%s(%.0fM: %+.2f%%)' % (n_, v / 1e6, g) for v, g, n_ in sp))
        p('  slope b = %+.2f percentage points of ppl per doubling of table size' % b)
        by_size = {}
        for v, g, _n in pts:
            by_size.setdefault(v, []).append(g)
        sizes = sorted(by_size)
        mean_g = {v: sum(by_size[v]) / len(by_size[v]) for v in sizes}
        mono = all(mean_g[sizes[i]] >= mean_g[sizes[i + 1]] for i in range(len(sizes) - 1))
        p('  per size (mean over seeds): ' + ', '.join('%.0fM: %+.2f%%' % (v / 1e6, mean_g[v]) for v in sizes))
        p('  monotone across sizes (more values -> gain not smaller): %s' % ('YES' if mono else 'NO'))
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(txt + '\n')


if __name__ == '__main__':
    main()
