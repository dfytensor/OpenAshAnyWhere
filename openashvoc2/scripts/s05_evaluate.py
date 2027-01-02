# -*- coding: utf-8 -*-
"""s05_evaluate.py — 留出集上的压缩率 / 无损 / 速度对比。

对比对象
  legacy      初代 OpenASHVoc（jieba + 23,004 id，open_ash_voc_agent.json）
  new135k     上一版尝试 NewOpenASHVoc（jieba + 漏斗短语，135,086 id）
  cl100k      tiktoken cl100k_base（GPT-4/3.5）
  o200k       tiktoken o200k_base（GPT-4o）
  voc2:*      OpenASHVoc2 各 profile（artifacts/<name>）
指标（每个留出集）
  bytes/token（UTF-8 字节利用率）、chars/token、token 数、无损回灌率、单进程编码速度、
  一阶熵 H1(bits/token) 与 id 空间利用率 H1/log2(V)
用法：  .venv\\Scripts\\python.exe scripts\\s05_evaluate.py [--tokenizers legacy,new135k,cl100k,o200k,voc2:u16] [--sets zh_ufw,en_ufw]
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load_tokenizer(name):
    """返回 (对象, vocab_size, 说明)。对象需有 encode(str)->list[int] 与 decode(list[int])->str。"""
    if name == 'legacy':
        sys.path.insert(0, C.REPO)
        from open_ash_voc import OpenASHVoc
        t0 = time.time()
        v = OpenASHVoc(agent_voc_path=C.LEGACY_AGENT)
        return v, len(v.token_to_id) + 1, 'jieba + 代理词表(初代)', time.time() - t0
    if name == 'new135k':
        sys.path.insert(0, C.REPO)
        import new_openash_voc as M
        t0 = time.time()
        v = M.NewOpenASHVoc()
        return v, v.vocab_size(), 'jieba + 漏斗短语 + 数位寻址(上一版)', time.time() - t0
    if name in ('cl100k', 'o200k'):
        import tiktoken
        t0 = time.time()
        enc = tiktoken.get_encoding(name + '_base')
        load = time.time() - t0
        enc.decode(['x'] if False else [65])
        return enc, enc.n_vocab, 'tiktoken ' + name, load
    if name.startswith('voc2:'):
        from openashvoc2.tokenizer import OpenASHVoc2
        p = os.path.join(C.ARTIFACTS, name[5:])
        t0 = time.time()
        v = OpenASHVoc2(p)
        return v, v.vocab_size, 'OpenASHVoc2 ' + name[5:], time.time() - t0
    raise ValueError(name)


def entropy(ids):
    n = len(ids)
    if not n:
        return 0.0
    h = 0.0
    for c in Counter(ids).values():
        p = c / n
        h -= p * math.log2(p)
    return h


def run(name, sets, max_bytes):
    tok, V, desc, load = load_tokenizer(name)
    out = {'vocab': V, 'desc': desc, 'load_s': round(load, 2), 'sets': {}}
    path = os.path.join(C.RESULTS, 'eval_%s.json' % name.replace(':', '_'))
    if len(sets) < len(C.eval_sets()) and os.path.exists(path):      # 只跑一部分留出集（--sets）：并入上次的其余结果
        try:
            old = json.load(open(path, encoding='utf-8'))
            if old.get('vocab') == V:
                out['sets'].update(old['sets'])
        except Exception:
            pass
    for s in sets:
        docs = C.read_docs(C.eval_path(s))
        nchar = nbytes = ntok = lossless = 0
        all_ids = []
        t0 = time.perf_counter()
        for d in docs:
            ids = tok.encode(d)
            ntok += len(ids)
            nchar += len(d)
            nbytes += len(d.encode('utf-8'))
            if len(all_ids) < 4_000_000:
                all_ids.extend(ids[:max(0, 4_000_000 - len(all_ids))])
        dt = time.perf_counter() - t0
        n_check = len(docs) if name.startswith('voc2') or name in ('cl100k', 'o200k') else min(400, len(docs))
        t1 = time.perf_counter()
        for d in docs[:n_check]:
            if tok.decode(tok.encode(d)) == d:
                lossless += 1
        dtd = time.perf_counter() - t1
        h1 = entropy(all_ids)
        r = {'docs': len(docs), 'chars': nchar, 'bytes': nbytes, 'tokens': ntok,
             'bytes_per_token': nbytes / max(1, ntok), 'chars_per_token': nchar / max(1, ntok),
             'tokens_per_char': ntok / max(1, nchar), 'lossless': lossless / max(1, n_check), 'lossless_checked': n_check,
             'Mchars_per_s': nchar / dt / 1e6, 'encode_s': dt, 'H1_bits': h1,
             'id_space_util': h1 / math.log2(V), 'bytes_per_id_bit': nbytes / max(1, ntok) / math.log2(V)}
        out['sets'][s] = r
        print('  %-10s bytes/token %.3f  chars/token %.3f  lossless %.1f%% (%d)  %.2f M字/s  H1 %.2f bits  util %.1f%%' % (
            s, r['bytes_per_token'], r['chars_per_token'], 100 * r['lossless'], n_check, r['Mchars_per_s'], h1, 100 * r['id_space_util']), flush=True)
        json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    allk = list(out['sets'])
    zh = [s for s in allk if s.startswith('zh') or s == 'mm_tail']
    allb = sum(out['sets'][s]['bytes'] for s in allk)
    alltt = sum(out['sets'][s]['tokens'] for s in allk)
    zb = sum(out['sets'][s]['bytes'] for s in zh)
    zt = sum(out['sets'][s]['tokens'] for s in zh)
    out['agg'] = {'all_bytes_per_token': allb / max(1, alltt), 'zh_bytes_per_token': zb / max(1, zt),
                  'all_chars_per_token': sum(out['sets'][s]['chars'] for s in allk) / max(1, alltt),
                  'zh_chars_per_token': sum(out['sets'][s]['chars'] for s in zh) / max(1, zt)}
    json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


def table(results, sets):
    names = list(results)
    print('\n### bytes/token（UTF-8 字节 / token）')
    print('| 分词器 | V | ' + ' | '.join(sets) + ' | zh混合 | 全部 |')
    print('|---|---|' + '---|' * (len(sets) + 2))
    for n in names:
        r = results[n]
        print('| %s | %s | ' % (n, format(r['vocab'], ',')) + ' | '.join('%.3f' % r['sets'][s]['bytes_per_token'] if s in r['sets'] else '-' for s in sets)
              + ' | %.3f | %.3f |' % (r['agg']['zh_bytes_per_token'], r['agg']['all_bytes_per_token']))
    print('\n### chars/token')
    print('| 分词器 | ' + ' | '.join(sets) + ' | zh混合 | 全部 |')
    print('|---|' + '---|' * (len(sets) + 2))
    for n in names:
        r = results[n]
        print('| %s | ' % n + ' | '.join('%.3f' % r['sets'][s]['chars_per_token'] if s in r['sets'] else '-' for s in sets)
              + ' | %.3f | %.3f |' % (r['agg']['zh_chars_per_token'], r['agg']['all_chars_per_token']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizers', default='voc2:u16')
    ap.add_argument('--sets', default='')
    ap.add_argument('--out', default='eval_table.json', help='结果文件名（results/ 下）；只想补测一个分词器时换个名字，别覆盖汇总表')
    a = ap.parse_args()
    sets = [s for s in a.sets.split(',') if s] or C.eval_sets()
    results = {}
    for name in a.tokenizers.split(','):
        if not name:
            continue
        print('== %s ==' % name, flush=True)
        t0 = time.time()
        results[name] = run(name, sets, 0)
        print('   done %.0fs' % (time.time() - t0), flush=True)
    table(results, sets)
    json.dump(results, open(os.path.join(C.RESULTS, a.out), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
