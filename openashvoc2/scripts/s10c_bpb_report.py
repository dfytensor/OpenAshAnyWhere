# -*- coding: utf-8 -*-
"""s10c_bpb_report.py — 汇总 BPB 训练对照（s10a / s10b）的结果：results/bpb/runs/*/log.jsonl → results/bpb_report.md + results/bpb.json。

两种口径都报：
  * 同训练 token 数（= 同步数、同 batch；算力近似相同，差别只在输出头 V·d 的矩阵乘）：各取最后一个评测点
  * 同看过的字节数：取所有分词器里最后一步字节数最小的那个作为目标，其余分词器在自己的曲线上按字节数线性插值
    （同一个分词器的"字节 / token"在整条曲线上是常数，所以字节数 = 步数 × 每 step token 数 × 字节 / token）
多 seed 取平均。没跑完的 run（final.json 里没有 final）不计入，除非加 --partial。
用法：  .venv\\Scripts\\python.exe scripts\\s10c_bpb_report.py [--runs results/bpb/runs] [--partial]
        GPU 那轮（2027-01-01/02，d=512 / 8 层 / 1 亿 token，fp16）的 run 放在 results/bpb_gpu/runs，加 --tag gpu
        -> results/bpb_gpu_report.md + results/bpb_gpu.json（CPU 的 bpb_report.md / bpb.json 不受影响）。
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
GROUPS = [('bpbset', ('bpbset',)), ('zh', ('zh_ufw', 'zh_mm', 'zh_sft', 'zh_wiki', 'mm_tail')), ('en', ('en_ufw', 'en_mm', 'en_gut')),
          ('code', ('code_stack', 'code_repo')), ('other', ('xlang', 'ru'))]
NICE = {'legacy': '初代 OpenASHVoc（jieba）', 'voc2_legacy23k': 'OpenASHVoc2 legacy23k', 'voc2_v6400': 'OpenASHVoc2 v6400',
        'voc2_u16_ml': 'OpenASHVoc2 u16_ml', 'voc2_u16': 'OpenASHVoc2 u16', 'voc2_v131072_ml': 'OpenASHVoc2 v131072_ml',
        'bpe_6400': '同语料 BPE 6,400', 'minimind': 'MiniMind2-V 分词器（6,400）', 'bpe_65536_ml': '同语料 BPE 65,536',
        'bpe_131072_ml': '同语料 BPE 131,072', 'o200k': 'BPE o200k（GPT-4o）', 'cl100k': 'BPE cl100k（GPT-4）',
        # 2027-01-01/02 的升级实验（scripts/s13_exp_tokenizer.py）：头部换成同语料 BPE 的片 + 西里尔片，全局 DP（ghead）
        'bpe_65536_ml_r2': '同语料 BPE 65,536（种子 1 复跑，留 checkpoint）',
        'bpe_65536_pool': 'BPE 65,536（直接在 LM 训练池上训练）',
        'exp_u16_ml_sub': 'u16_ml · sub（尾部不走数位码）', 'exp_u16_ml_subc4400': 'u16_ml · subc4400', 'exp_u16_ml_subc4400w8000': 'u16_ml · subc4400w8000',
        'exp_u16_ml_subc4400w16000': 'u16_ml · subc4400w16000',
        'exp_u16_ml_ghead_poolcyr4000': 'ghead poolcyr4000（全局 DP，rp0.5）',
        'exp_u16_ml_ghead_poolcyr4000_rp2.0': 'ghead poolcyr4000 · rp2.0',
        'exp_u16_ml_ghead_poolcyr4000_rp3.0': 'ghead poolcyr4000 · rp3.0',
        'exp_u16_ml_ghead_poolcyr12k_rp2.0': 'ghead poolcyr12k · rp2.0（12k 西里尔片）',
        'exp_u16_ml_ghead_poolcyr12k_rp3.0': 'ghead poolcyr12k · rp3.0',
        'exp_u16_ml_ghead_poolcyr12k_rp4.0': 'ghead poolcyr12k · rp4.0',
        'exp_u16_ml_ghead_poolcyr12k_rp6.0': 'ghead poolcyr12k · rp6.0',
        'exp_u16_ml_ghead_mlcyr12k_rp2.0': 'ghead mlcyr12k · rp2.0（同语料 BPE-ml 的词条按 merge 顺序 + 12k 西里尔片，不用训练池）',
        'exp_u16_ml_ghead_phr8kru300': 'ghead phr8kru300（rp0.5）', 'exp_u16_ml_ghead_phr8kru300sm4k': 'ghead phr8kru300sm4k（rp0.5）'}


def nice(tok):
    """显示名：NICE 里有的用 NICE，其它 exp_ 名字缩短成 'ghead …'。"""
    if tok in NICE:
        return NICE[tok]
    return tok.replace('exp_u16_ml_', '') + '（实验）'


def group_values(rec):
    """一个评测点 → {组名: BPB}（逐集 BPB 按该集字节数加权）。'all' = 13 个评测集按字节加权（不用日志里的 bpb_all：
    早期的 sub / subc4400 两个 run 的评测文件还是 39 组的旧格式，bpb_all 不可比）。"""
    ev, nb = rec['eval'], rec['_bytes']
    out = {}
    for g, sets in GROUPS:
        num = den = 0.0
        for s in sets:
            if s in ev and s in nb:
                num += ev[s] * nb[s]
                den += nb[s]
        out[g] = num / den if den else float('nan')
    num = den = 0.0
    for s, b in nb.items():
        if s in ev:
            num += ev[s] * b
            den += b
    out['all'] = num / den if den else float('nan')
    return out


def gv(rec):
    return dict(rec, **group_values(rec))


def interp(r0, r1, t):
    """两个评测点之间按字节数线性插值（数值字段逐个插值，eval 子表也插值）。"""
    out = {}
    for k, v in r0.items():
        v1 = r1.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(v1, (int, float)) and k not in ('step',):
            out[k] = v + t * (v1 - v)
        elif isinstance(v, dict) and isinstance(v1, dict):
            out[k] = {kk: vv + t * (v1[kk] - vv) for kk, vv in v.items() if kk in v1} if all(isinstance(x, (int, float)) for x in v.values()) else dict(v)
        else:
            out[k] = v
    return out


def at_bytes(log, mb):
    """该 run 的曲线上"看过 mb 兆字节"时的评测点。"""
    if mb <= log[0]['MB_seen']:
        return log[0]
    if mb >= log[-1]['MB_seen']:
        return log[-1]
    for r0, r1 in zip(log, log[1:]):
        if r0['MB_seen'] <= mb <= r1['MB_seen']:
            return interp(r0, r1, (mb - r0['MB_seen']) / max(1e-12, r1['MB_seen'] - r0['MB_seen']))
    return log[-1]


def at_flops(log, gf_target):
    """该 run 的曲线上"训练算力达到 gf_target（GFLOP）"时的评测点。算力 = token 数 × 每 token 的前向 + 反向 FLOPs，
    与词表大小有关（输出头 V·d）。评测点之间按 log(步数) 线性插值；目标点早于第一个评测点时取第一个（偏乐观）。"""
    import math
    if not log or 'GFLOP_seen' not in log[0]:
        return None
    if gf_target <= log[0]['GFLOP_seen']:
        return dict(log[0], _early=True)
    if gf_target >= log[-1]['GFLOP_seen']:
        return dict(log[-1], _early=False)
    for r0, r1 in zip(log, log[1:]):
        if r0['GFLOP_seen'] <= gf_target <= r1['GFLOP_seen']:
            t = math.log(gf_target / r0['GFLOP_seen']) / math.log(r1['GFLOP_seen'] / r0['GFLOP_seen'])
            return dict(interp(r0, r1, t), _early=False)
    return dict(log[-1], _early=False)


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float('nan')


def spread(xs):
    xs = [x for x in xs if x == x]
    return (max(xs) - min(xs)) if len(xs) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=os.path.join(C.ROOT, 'results', 'bpb', 'runs'))
    ap.add_argument('--partial', action='store_true')
    ap.add_argument('--tag', default='', help='输出文件名后缀（如 gpu -> results/bpb_gpu_report.md、results/bpb_gpu.json）')
    a = ap.parse_args()
    runs = {}
    for p in sorted(glob.glob(os.path.join(a.runs, '*', 'final.json'))):
        try:
            cfg = json.load(open(p, encoding='utf-8'))
        except Exception:
            continue
        if 'final' not in cfg and not a.partial:
            continue
        if cfg.get('stopped'):                  # 被提前停掉的 run（"被超过就不再训练"的规则）：步数不够，不进表
            continue
        log = []
        try:
            for line in open(os.path.join(os.path.dirname(p), 'log.jsonl'), encoding='utf-8'):
                if line.strip():
                    log.append(json.loads(line))
        except OSError:
            pass
        if log:
            runs.setdefault(cfg['tok'], {})[cfg['seed']] = {'cfg': cfg, 'log': log}
    if not runs:
        print('没有可用的 run')
        return
    order = sorted(runs, key=lambda k: list(NICE).index(k) if k in NICE else 99)
    cfg0 = next(iter(runs.values()))
    cfg0 = next(iter(cfg0.values()))['cfg']
    bytes_of = {g: v['bytes'] for g, v in cfg0['eval_groups'].items()}
    curves = {}                                    # (tok, seed) -> 带各组 BPB 的评测点列表
    for tok, rs in runs.items():
        for seed, r in rs.items():
            fpt = r['cfg']['flops_per_token_train']
            for rec in r['log']:
                rec['_bytes'] = bytes_of
                rec['GFLOP_seen'] = rec['tokens_seen'] * fpt / 1e9
            curves[(tok, seed)] = [gv(x) for x in r['log']]
    mb_final = {tok: min(c[-1]['MB_seen'] for (t, s), c in curves.items() if t == tok) for tok in runs}
    mb_common = min(mb_final.values())
    tps = cfg0['batch'] * cfg0['ctx']
    tokens_final = max(c[-1]['step'] for c in curves.values()) * tps
    pool = json.load(open(os.path.join(C.DATA, 'bpb', 'pool_manifest.json'), encoding='utf-8'))
    n_seeds = sorted({len(rs) for rs in runs.values()})
    L = []
    L.append('# BPB 训练对照：固定模型、数据、步数，只换分词器\n')
    dev = ('GPU，fp16 autocast（交叉熵 fp32）' if cfg0.get('fp16') else 'GPU，bf16 autocast（交叉熵 fp32）' if cfg0.get('bf16') else 'CPU，fp32')
    L.append('模型：标准 pre-norm Transformer（RMSNorm + RoPE + SwiGLU），d=%d，%d 层，%d 头，ctx=%d；主干 %.2fM 参数对每个分词器**逐位相同**'
             '（同一个种子下先建主干再建 embedding / 输出头），输入 embedding 与输出头不共享，占 2·V·d。AdamW(0.9, 0.95)，warmup + 余弦，'
             '峰值学习率 %g，%s。每个 step %s 个 token，共 %d 步 = **%.1fM token**。' % (
                 cfg0['d'], cfg0['layers'], cfg0['heads'], cfg0['ctx'], cfg0['backbone_params'] / 1e6, cfg0['lr'], dev,
                 format(tps, ','), tokens_final // tps, tokens_final / 1e6))
    L.append('数据：与词表的统计语料、留出集都不重叠的新切片（中文 %.0f%% / 英文 %.0f%% / 代码 %.0f%%，共 %.0f MB），'
             '所有分词器读同一批文档、同一个顺序，看到的字节完全相同。评测原文与分词器无关：仓库的 bpb_set（每 4 篇取 1，%d 篇）'
             '+ 12 个留出集各前 4 万字符；BPB = ΣNLL / (Σ UTF-8 字节 × ln2)，与 eval_bpb.py 同口径（每篇单独评分，第一个 token 只作输入）。' % (
                 100 * pool['sources']['zh_ufw']['chars'] / pool['chars'] + 100 * pool['sources']['zh_mm']['chars'] / pool['chars']
                 + 100 * pool['sources']['zh_sft']['chars'] / pool['chars'] + 100 * pool['sources']['zh_wiki']['chars'] / pool['chars'],
                 100 * pool['sources']['en_ufw']['chars'] / pool['chars'], 100 * pool['sources']['code_stack']['chars'] / pool['chars'],
                 pool['bytes'] / 2**20, cfg0['eval_groups']['bpbset']['docs']))
    # "无损回灌"这句话只对初代分词器成立（它丢了部分字符）；别的分词器都是 n/n，不必说
    legacy_lossless = next((r['cfg']['lossless_bpbset'] for r in runs.get('legacy', {}).values() if 'lossless_bpbset' in r['cfg']), None)
    lossless_note = ''
    if legacy_lossless and int(legacy_lossless.split('/')[0]) < int(legacy_lossless.split('/')[1]):
        lossless_note = '初代分词器在 bpb_set 上只有 %s 的文档能无损回灌（丢了部分字符），它的 BPB 仍然按原文的字节数计。' % legacy_lossless
    L.append('每个分词器 %s 个 seed 的平均。%s\n' % (' / '.join(map(str, n_seeds)), lossless_note))
    hdr = '| 分词器 | id 数 | 参数 | 字节/token | ' + ' | '.join('%s' % g for g, _ in GROUPS) + ' | 全部 |'
    sep = '|' + '---|' * (5 + len(GROUPS) + 1)
    gf_final = {tok: min(c[-1]['GFLOP_seen'] for (t, s), c in curves.items() if t == tok) for tok in runs}
    gf_common = min(gf_final.values())
    flops_note = ' / '.join('%s 个 id → %.0f MFLOP' % (format(v, ','), f / 1e6) for v, f in
                            sorted({(next(iter(runs[t].values()))['cfg']['vocab'], next(iter(runs[t].values()))['cfg']['flops_per_token_train']) for t in runs}))
    for title, pick, note in (
            ('同训练 token 数（各 %.1fM token）' % (tokens_final / 1e6), lambda c: c[-1],
             '同步数、同 batch。每个 token 的算力与词表大小有关（输出头 V·d 的矩阵乘），所以词表大的分词器在这里其实多花了算力：%s。' % flops_note),
            ('同看过的字节数（各 %.1f MB）' % mb_common, lambda c: at_bytes(c, mb_common),
             '字节 / token 小的分词器在这里多花了算力和步数（同样的字节要用更多 token）。'),
            ('同算力（各 %.0f TFLOP = token 数 × 每 token FLOP）' % (gf_common / 1e3), lambda c: at_flops(c, gf_common),
             '取所有分词器里总算力最小的那一个为准，其余分词器在自己的曲线上按算力插值（评测点之间按 log(步数) 线性插值，'
             '目标点早于第 50 步的取第 50 步并标 ≥）。这一列对词表大的分词器最不利：它们的 token 少、每 token 的输出头又大。')):
        L.append('\n## %s\n' % title)
        L.append(note + '\n')
        L.append(hdr)
        L.append(sep)
        table = {}
        for tok in order:
            cfg = next(iter(runs[tok].values()))['cfg']
            row = {}
            for g, _ in GROUPS + [('all', ())]:
                pts = [pick(c) for (t, s), c in curves.items() if t == tok and pick(c) is not None]
                row[g] = mean([p[g] for p in pts])
                row[g + '_sp'] = spread([p[g] for p in pts])
                row[g + '_early'] = any(p.get('_early') for p in pts)
            table[tok] = (cfg, row)
        best = {g: min(r[g] for _, r in table.values() if r[g] == r[g]) for g, _ in GROUPS + [('all', ())]}
        for tok, (cfg, row) in table.items():
            def cell(g):
                v = row[g]
                if v != v:
                    return '—'
                s = ' ±%.3f' % row[g + '_sp'] if row[g + '_sp'] >= 0.0005 else ''
                pre = '≥' if row.get(g + '_early') else ''
                return pre + ('**%.4f**' % v if v <= best[g] + 1e-9 else '%.4f' % v) + s
            L.append('| %s | %s | %.1fM | %.3f | ' % (nice(tok), format(cfg['vocab'], ','), cfg['params'] / 1e6, cfg['bytes_per_token_train'])
                     + ' | '.join(cell(g) for g, _ in GROUPS) + ' | %s |' % cell('all'))
        L.append('\n加粗 = 该列最好；"±" 是 seed 之间的极差（只有一个 seed 时不显示）。')
    L.append('\n## 相对各列最好者（同训练 token 数；负数 = BPB 更高 = 更差）\n')
    L.append('| 分词器 | ' + ' | '.join(g for g, _ in GROUPS) + ' | 全部 |')
    L.append(sep)
    base = {}
    vals = {}
    for tok in order:
        vals[tok] = {g: mean([c[-1][g] for (t, s), c in curves.items() if t == tok]) for g, _ in GROUPS + [('all', ())]}
        for g, v in vals[tok].items():
            if v == v:
                base[g] = min(base.get(g, 9e9), v)
    for tok in order:
        L.append('| %s | ' % nice(tok) + ' | '.join('%.1f%%' % (100 * (vals[tok][g] / base[g] - 1)) for g, _ in GROUPS)
                 + ' | %.1f%% |' % (100 * (vals[tok]['all'] / base['all'] - 1)))
    L.append('\n## 训练曲线（bpb_set 的 BPB，seed 平均）\n')
    L.append('| step | ' + ' | '.join(nice(t).replace('OpenASHVoc2 ', '') for t in order) + ' |')
    L.append('|---|' + '---|' * len(order))
    for st in sorted({x['step'] for cs in curves.values() for x in cs}):
        row = []
        for t in order:
            v = mean([next((c['bpbset'] for c in cs if c['step'] == st), float('nan')) for (tt, s), cs in curves.items() if tt == t])
            row.append('%.4f' % v if v == v else '—')
        L.append('| %d | ' % st + ' | '.join(row) + ' |')
    out = '\n'.join(L) + '\n'
    sfx = ('_' + a.tag) if a.tag else ''
    path = os.path.join(C.RESULTS, 'bpb%s_report.md' % sfx)
    open(path, 'w', encoding='utf-8').write(out)
    json.dump({'config': {k: cfg0[k] for k in ('d', 'layers', 'heads', 'ctx', 'batch', 'lr', 'backbone_params')},
               'device': {'device': cfg0.get('device'), 'fp16': bool(cfg0.get('fp16')), 'bf16': bool(cfg0.get('bf16'))},
               'tokens_final': tokens_final, 'MB_common': mb_common,
               'runs': {'%s_s%d' % (t, s): {'cfg': runs[t][s]['cfg'], 'log': c} for (t, s), c in curves.items()}},
              open(os.path.join(C.RESULTS, 'bpb%s.json' % sfx), 'w', encoding='utf-8'), ensure_ascii=False)
    print(out)
    print('→ %s' % path)


if __name__ == '__main__':
    main()
