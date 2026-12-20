# -*- coding: utf-8 -*-
"""summarize.py — 汇总 artifacts/*/meta.json、results/eval_*.json、results/bench_*.json，输出 Markdown 表。

用法：  .venv\\Scripts\\python.exe scripts\\summarize.py --out results\\summary.md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ORDER = ['legacy', 'minimind_like', 'new135k', 'cl100k', 'o200k',
         'bpe6400', 'bpe32768', 'bpe65536', 'bpe131072', 'bpe65536_ml', 'bpe131072_ml',
         'voc2:v6400', 'voc2:legacy23k', 'voc2:v32768', 'voc2:u16', 'voc2:v98304', 'voc2:v131072',
         'voc2:u16_ml', 'voc2:v131072_ml', 'voc2:v131072_xl', 'voc2:v262144_xl',
         'voc2:u16_bi_noas', 'voc2:v131072_noas',
         'voc2:u16_r1', 'voc2:u16_r2', 'voc2:u16_nomerge', 'voc2:u16_nosub', 'voc2:u16_unforced', 'voc2:u16_zhonly']
SETS = C.eval_sets() if os.path.exists(os.path.join(C.DATA, 'manifest.json')) else []
LABEL = {
    'legacy': '初代 OpenASHVoc（jieba，23,004）', 'new135k': '上一版 NewOpenASHVoc（jieba，135,086）',
    'cl100k': 'BPE cl100k（GPT-4，100,277）', 'o200k': 'BPE o200k（GPT-4o，200,019）',
    'bpe6400': 'BPE 6,400（同语料训练）', 'bpe32768': 'BPE 32,768（同语料训练）',
    'bpe65536': 'BPE 65,536（同语料训练）', 'bpe131072': 'BPE 131,072（同语料训练）',
    'bpe65536_ml': 'BPE 65,536（同语料、全语言权重训练）', 'bpe131072_ml': 'BPE 131,072（同语料、全语言权重训练）',
    'voc2:v6400': 'OpenASHVoc2 v6400（6,400）', 'voc2:legacy23k': 'OpenASHVoc2 legacy23k',
    'voc2:v32768': 'OpenASHVoc2 v32768',
    'voc2:u16': 'OpenASHVoc2 u16（65,536，中文为主）', 'voc2:v98304': 'OpenASHVoc2 v98304',
    'voc2:v131072': 'OpenASHVoc2 v131072（中文为主）',
    'voc2:u16_ml': 'OpenASHVoc2 u16_ml（65,536，全语言权重）', 'voc2:v131072_ml': 'OpenASHVoc2 v131072_ml（131,072，全语言权重）',
    'voc2:v131072_xl': 'OpenASHVoc2 v131072_xl（131,072，多语言版）', 'voc2:v262144_xl': 'OpenASHVoc2 v262144_xl（262,144，多语言版）',
    'voc2:u16_bi_noas': 'u16_bi_noas（65,536，同权重，空格不贴词 = 旧设计）',
    'voc2:v131072_noas': 'v131072_noas（131,072，中文为主，空格不贴词 = 旧设计）',
    'voc2:u16_r1': 'u16 · r1 规则（保守）', 'voc2:u16_r2': 'u16 · r2 规则（均衡）',
    'voc2:u16_nomerge': 'u16 · 不做短语回并', 'voc2:u16_nosub': 'u16 · 关闭子词层', 'voc2:u16_unforced': 'u16 · 子词表不强制进头部',
    'voc2:u16_zhonly': 'u16 · 只优化中文',
}
SKIP_ART = ('_pre', 'bi0', '_mini', 'noas', '_sweep', 'bpe')


def label(n):
    return LABEL.get(n, 'OpenASHVoc2 ' + n[5:] if n.startswith('voc2:') else n)


def load_evals():
    out = {}
    for n in ORDER:
        p = os.path.join(C.RESULTS, 'eval_%s.json' % n.replace(':', '_'))
        if os.path.exists(p):
            out[n] = json.load(open(p, encoding='utf-8'))
    return out


def pct(a, b):
    return '—' if (a is None or b is None) else '%+.1f%%' % (100 * (a / b - 1))


def val(r, s, key):
    return r['sets'][s][key] if (r and s in r['sets']) else None


def n_sub(m):
    """meta['n_subwords']：新产物是 {文字: 条数}，旧产物是整数。"""
    v = m.get('n_subwords', 0)
    return sum(v.values()) if isinstance(v, dict) else v


def main():
    if '--out' in sys.argv:
        sys.stdout = open(sys.argv[sys.argv.index('--out') + 1], 'w', encoding='utf-8')
    print('# 结果汇总（由 scripts/summarize.py 自动生成）\n')
    prof = {}
    if os.path.isdir(C.ARTIFACTS):
        for fn in os.listdir(C.ARTIFACTS):
            if fn.startswith('build_report') or fn.startswith('variants_report'):
                try:
                    prof.update(json.load(open(os.path.join(C.ARTIFACTS, fn), encoding='utf-8')).get('profiles', {}))
                except Exception:
                    pass
    dirs = []
    if os.path.isdir(C.ARTIFACTS):
        for name in sorted(os.listdir(C.ARTIFACTS)):
            mp = os.path.join(C.ARTIFACTS, name, 'meta.json')
            if os.path.exists(mp) and not name.startswith('_') and not any(s in name for s in SKIP_ART):
                m = json.load(open(mp, encoding='utf-8'))
                m.update({k: v for k, v in prof.get(name, {}).items() if k in ('rounds', 'converged')})
                dirs.append((name, m))
    if dirs:
        print('## A. OpenASHVoc2 各产物的词表布局（估计字/token = 统计混合语料上的自洽估计）\n')
        print('| 产物 | V（真实 id） | H（头部） | a | b | 数位 id | 可寻址词表 | 尾部条数 | 回并（头部/尾部） | 子词 | 空格贴词 | 强制进头部 | 估计字/token | 轮数 |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for name, m in dirs:
            print('| %s | %s | %s | %d | %d | %d | %s | %s | %d / %d | %s | %s | %s | %.3f | %s |' % (
                name, format(m['V'], ','), format(m['H'], ','), m['a'], m['b'], m['digit_ids'], format(m['addressable'], ','),
                format(m['tail'], ','), m['n_head_merges'], m['n_tail_merges'], format(n_sub(m), ','),
                '是' if m.get('attach_space') else '否', format(m.get('n_forced', 0), ','),
                m['estimate_chars_per_token'],
                ('%d%s' % (m['rounds'], '' if m.get('converged', True) else '（未收敛）')) if m.get('rounds') else '-'))
        print()
    ev = load_evals()
    if ev and SETS:
        zh = [s for s in SETS if s.startswith('zh') or s == 'mm_tail']

        def table(title, key, fmt, agg_a, agg_b):
            print('## %s\n' % title)
            print('| 分词器 | id 数 | ' + ' | '.join(SETS) + ' | 中文混合 | 全部 |')
            print('|---|---|' + '---|' * (len(SETS) + 2))
            for n, r in ev.items():
                cells = [(fmt % r['sets'][s][key]) if s in r['sets'] else '—' for s in SETS]
                print('| %s | %s | ' % (label(n), format(r['vocab'], ',')) + ' | '.join(cells) + ' | %s | %s |' % (fmt % r['agg'][agg_a], fmt % r['agg'][agg_b]))
            print()

        def rel_table(title, key, base_name, agg_a, agg_b):
            base = ev.get(base_name)
            if not base:
                return
            print('## %s\n' % title)
            print('| 分词器 | ' + ' | '.join(SETS) + ' | 中文混合 | 全部 | 赢的留出集 |')
            print('|---|' + '---|' * (len(SETS) + 3))
            for n, r in ev.items():
                if n == base_name:
                    continue
                cells = [pct(val(r, s, key), val(base, s, key)) for s in SETS]
                wins = sum(1 for s in SETS if val(r, s, key) is not None and val(base, s, key) is not None and val(r, s, key) > val(base, s, key))
                print('| %s | ' % label(n) + ' | '.join(cells) + ' | %s | %s | %d / %d |' % (
                    pct(r['agg'][agg_a], base['agg'][agg_a]), pct(r['agg'][agg_b], base['agg'][agg_b]), wins, len(SETS)))
            print()

        table('B. 留出集 bytes/token（UTF-8 字节 ÷ token 数，越高越好）', 'bytes_per_token', '%.3f', 'zh_bytes_per_token', 'all_bytes_per_token')
        # 等预算对照：同一份语料训练的 BPE vs 相同 id 数的 OpenASHVoc2
        pairs = [('6,400', 'bpe6400', 'voc2:v6400'), ('23,005', None, 'voc2:legacy23k'), ('32,768', 'bpe32768', 'voc2:v32768'),
                 ('65,536', 'bpe65536', 'voc2:u16'), ('65,536 全语言权重', 'bpe65536_ml', 'voc2:u16_ml'),
                 ('131,072', 'bpe131072', 'voc2:v131072'), ('131,072 全语言权重', 'bpe131072_ml', 'voc2:v131072_ml')]
        if any(b in ev for _, b, _ in pairs):
            print('### 等预算对照（同一份语料训练的 BPE vs 相同 id 数的 OpenASHVoc2，bytes/token）\n')
            print('| id 预算 | 分词器 | ' + ' | '.join(SETS) + ' | 中文混合 | 全部 |')
            print('|---|---|' + '---|' * (len(SETS) + 2))
            for budget, b, v in pairs:
                if b and b in ev:
                    r = ev[b]
                    print('| %s | %s | ' % (budget, label(b)) + ' | '.join('%.3f' % r['sets'][s]['bytes_per_token'] if s in r['sets'] else '—' for s in SETS)
                          + ' | %.3f | %.3f |' % (r['agg']['zh_bytes_per_token'], r['agg']['all_bytes_per_token']))
                if v in ev:
                    r = ev[v]
                    cells = []
                    for s in SETS:
                        if s not in r['sets']:
                            cells.append('—')
                            continue
                        x = '%.3f' % r['sets'][s]['bytes_per_token']
                        if b and b in ev and s in ev[b]['sets']:
                            x += ' (%s)' % pct(r['sets'][s]['bytes_per_token'], ev[b]['sets'][s]['bytes_per_token'])
                        cells.append(x)
                    print('| %s | **%s** | ' % (budget, label(v)) + ' | '.join(cells) + ' | **%.3f** | **%.3f** |' % (
                        r['agg']['zh_bytes_per_token'], r['agg']['all_bytes_per_token']))
            print('\n括号内是相对同预算 BPE 的提升。\n')
        table('C. 留出集 chars/token', 'chars_per_token', '%.3f', 'zh_chars_per_token', 'all_chars_per_token')
        rel_table('D. 相对 BPE o200k（GPT-4o，200,019 词表）的 bytes/token', 'bytes_per_token', 'o200k', 'zh_bytes_per_token', 'all_bytes_per_token')
        rel_table('E. 相对初代 OpenASHVoc 的 bytes/token', 'bytes_per_token', 'legacy', 'zh_bytes_per_token', 'all_bytes_per_token')
        print('## F. 无损回灌与 id 空间利用率（留出集）\n')
        print('| 分词器 | ' + ' | '.join('%s 无损%%' % s for s in SETS) + ' | H1(bits/token) zh_ufw | H1/log2V | bytes/id-bit |')
        print('|---|' + '---|' * (len(SETS) + 3))
        for n, r in ev.items():
            cells = ['%.1f' % (100 * r['sets'][s]['lossless']) if s in r['sets'] else '—' for s in SETS]
            z = r['sets'].get('zh_ufw', {})
            print('| %s | ' % label(n) + ' | '.join(cells) + ' | %.2f | %.1f%% | %.3f |' % (
                z.get('H1_bits', 0), 100 * z.get('id_space_util', 0), z.get('bytes_per_id_bit', 0)))
        print('\n## G. 单进程编码速度（M 字符/s，留出集全文；含加载后的首次编码）\n')
        print('| 分词器 | 加载 s | ' + ' | '.join(SETS) + ' |')
        print('|---|---|' + '---|' * len(SETS))
        for n, r in ev.items():
            print('| %s | %.2f | ' % (label(n), r['load_s']) + ' | '.join('%.2f' % r['sets'][s]['Mchars_per_s'] if s in r['sets'] else '—' for s in SETS) + ' |')
    for fn in sorted(os.listdir(C.RESULTS)) if os.path.isdir(C.RESULTS) else []:
        if fn.startswith('bench_') and fn.endswith('.json'):
            b = json.load(open(os.path.join(C.RESULTS, fn), encoding='utf-8'))
            print('\n## H. 基准 %s\n' % fn)
            rows = []
            lv = b.get('load_voc2', {})
            ll = b.get('load_legacy', {})
            rows.append(('加载时间', '%.2f s' % ll.get('seconds', 0), '%.2f s' % lv.get('seconds', 0)))
            rows.append(('常驻内存增量', '%+.0f MB' % ll.get('rss_delta_mb', 0), '%+.0f MB' % lv.get('rss_delta_mb', 0)))
            for s in ('zh_ufw', 'en_ufw', 'zh_sft', 'code_repo'):
                a = b.get('encode_legacy', {}).get(s)
                c = b.get('encode_voc2', {}).get(s)
                if c:
                    rows.append(('编码 %s' % s, '%.2f M字/s' % a['Mchars_per_s'] if a else '—',
                                 '%.2f M字/s（%.2f M token/s；缓存热了以后 %.2f M字/s）' % (
                                     c['Mchars_per_s'], c['Mtokens_per_s'], c.get('Mchars_per_s_warm', c['Mchars_per_s']))))
            dl = b.get('decode_legacy', {}).get('Mids_per_s')
            rows.append(('解码 zh_ufw', '%.2f M id/s' % dl if dl else '—', '%.2f M id/s' % b.get('decode_voc2', {}).get('Mids_per_s', 0)))
            print('| 项 | 初代 OpenASHVoc | OpenASHVoc2 %s |' % lv.get('artifact', ''))
            print('|---|---|---|')
            for r in rows:
                print('| %s | %s | %s |' % r)
            bd = b.get('breakdown_voc2')
            if bd:
                print('\n耗时拆分（zh_ufw 单进程 %d 字）：rjieba 切分 %.2fs（%.2f M字/s）｜带回并切分 %.2fs｜完整编码 %.2fs（%.2f M字/s）' % (
                    bd['chars'], bd['rjieba_cut_s'], bd['Mchars_per_s_cut_only'], bd['segment_merge_s'], bd['encode_s'], bd['Mchars_per_s_encode']))
            hk = b.get('hot_k')
            if hk:
                print('\n热区 hot_k（M字/s / 每百万 token 冷区查找）：' + '；'.join(
                    '%s: ' % k + '，'.join('%s %.2f / %.0f' % (s, v[s]['Mchars_per_s'], v[s]['cold_per_Mtok']) for s in v) for k, v in hk.items()))
            mp = b.get('multiproc')
            if mp:
                print('\n多进程扩展性（zh_ufw 留出集）：' + '；'.join('%s workers %.1f M字/s / %.1f M token/s' % (w, v['Mchars_per_s'], v['Mtokens_per_s']) for w, v in mp.items()))


if __name__ == '__main__':
    main()
