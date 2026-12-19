# -*- coding: utf-8 -*-
"""s09_public_bench.py — 在公开基准数据上评测，口径照搬 Tokka-Bench（github.com/bgub/tokka-bench，arXiv 2610.08794）。

Tokka-Bench 的取样方式：对 FineWeb-2 的前 99 种自然语言和 FineWeb 英文，用 datasets 流式读取每种语言的 train split，
从头开始攒文档直到 2 MiB，用 "\\n" 拼接后截断到正好 2 MiB；每种语言算 bytes/token 等指标。它已经公布了 7 个分词器
（GPT-2、GPT-4、gpt-oss、Llama 3.1、Gemma 3、Qwen3、Kimi K2）的逐语言结果。

这里用 HTTP Range 请求远程读 parquet 的前几个 row group（经 hf-mirror，不下载整片），复现同样的 2 MiB 样本，
再把 OpenASHVoc2 放进去和这 7 个已公布的结果比。样本是否复现对了，有两个自检：
  1. 公布结果里每种语言带一段 300 字节的原文摘录和它的字节偏移，核对它是否出现在我们样本的同一位置；
  2. 用 tiktoken 的 o200k 在我们的样本上重算，和它公布的 gpt-oss 数字对比。
StarCoder（bigcode/starcoderdata）需要授权才能下载，这里不跑代码语言。

用法：
  .venv\\Scripts\\python.exe scripts\\s09_public_bench.py fetch   [--workers 8]     # 取样本到 data/public_bench/
  .venv\\Scripts\\python.exe scripts\\s09_public_bench.py eval    [--artifacts u16_ml,v131072_ml]
参考文件（Tokka-Bench 的 data/results/*.json 和 src/fineweb-2-languages.csv）放在 data/ext/tokka-bench/，
用 gh 取： gh api repos/bgub/tokka-bench/contents/<path>（见 fetch_reference()）。
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REF_DIR = os.path.join(C.DATA, 'ext', 'tokka-bench')
SAMPLE_DIR = os.path.join(C.DATA, 'public_bench')
BASE = 'https://hf-mirror.com/datasets/'
MB = 1024 * 1024
TARGET = int(2.0 * MB)                         # Tokka-Bench 默认 2 MB = 2 × 1024 × 1024 字节
REF_TOKENIZERS = ['gpt-oss', 'Qwen3', 'Kimi K2', 'Gemma 3', 'Llama 3.1', 'GPT-4', 'GPT-2']


def fetch_reference():
    """取 Tokka-Bench 的参考结果和语言表（需要 gh 已登录）。"""
    os.makedirs(os.path.join(REF_DIR, 'src'), exist_ok=True)
    os.makedirs(os.path.join(REF_DIR, 'data', 'results'), exist_ok=True)
    files = ['src/fineweb-2-languages.csv'] + ['data/results/%s.json' % n for n in REF_TOKENIZERS]
    for p in files:
        dst = os.path.join(REF_DIR, *p.split('/'))
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            continue
        r = subprocess.run(['gh', 'api', 'repos/bgub/tokka-bench/contents/' + p], capture_output=True)
        if r.returncode != 0:
            raise SystemExit('取不到 %s：gh api 失败（%s）' % (p, r.stderr.decode('utf-8', 'replace')[:200]))
        import base64
        open(dst, 'wb').write(base64.b64decode(json.loads(r.stdout.decode('utf-8-sig'))['content']))
        print('  fetched', p)


def parse_size(s):
    s = str(s).strip()
    if 'TB' in s:
        return float(s.replace('TB', '')) * 1000
    if 'GB' in s:
        return float(s.replace('GB', ''))
    if 'MB' in s:
        return float(s.replace('MB', '')) / 1000
    return 0.0


def languages(n_natural=99):
    """和 Tokka-Bench 的 get_top_languages(n) + get_english_fineweb() 相同的语言集合与顺序。"""
    rows = list(csv.DictReader(open(os.path.join(REF_DIR, 'src', 'fineweb-2-languages.csv'), encoding='utf-8')))
    rows = [{k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()} for r in rows]
    rows = [r for r in rows if r.get('Name') and r.get('Script') and r.get('ISO 639-3 code') != 'Total']
    for r in rows:
        r['_size'] = parse_size(r.get('Disk size', ''))
    top = sorted(rows, key=lambda r: -r['_size'])[:n_natural]
    out = [{'key': '%s-%s' % (r['ISO 639-3 code'], r['Script']), 'subset': r['Subset'], 'name': r['Name'], 'script': r['Script'],
            'source': 'fineweb2', 'cfg': r['Subset']} for r in top]
    out.append({'key': 'eng-Latn', 'subset': 'sample-10BT', 'name': 'English (FineWeb)', 'script': 'Latn', 'source': 'fineweb', 'cfg': 'sample-10BT'})
    return out


def first_parquet_url(info):
    """该语言 train split 的第一个 parquet（datasets 流式读取从这个文件的第一行开始）。"""
    if info['source'] == 'fineweb':
        return BASE + 'HuggingFaceFW/fineweb/resolve/main/sample/10BT/000_00000.parquet'
    d = BASE + 'HuggingFaceFW/fineweb-2/resolve/main/data/%s/train/' % info['cfg']
    import urllib.request
    from remote import UA
    cand = d + '000_00000.parquet'
    try:
        with urllib.request.urlopen(urllib.request.Request(cand, headers=UA, method='HEAD'), timeout=60):
            return cand
    except Exception:
        pass
    import json as _json
    api = 'https://hf-mirror.com/api/datasets/HuggingFaceFW/fineweb-2/tree/main/data/%s/train' % info['cfg']
    with urllib.request.urlopen(urllib.request.Request(api, headers=UA), timeout=60) as r:
        files = sorted(f['path'] for f in _json.loads(r.read().decode('utf-8')) if f['path'].endswith('.parquet'))
    if not files:
        return None
    return BASE + 'HuggingFaceFW/fineweb-2/resolve/main/' + files[0]


def fetch_sample(info):
    """复现 load_real_sample_text：从头攒文档到 2 MiB，"\\n" 拼接，截断到正好 target 字节。"""
    import pyarrow.parquet as pq
    from remote import HttpFile
    path = os.path.join(SAMPLE_DIR, info['key'] + '.txt')
    if os.path.exists(path):
        return info['key'], 'cached'
    url = first_parquet_url(info)
    if url is None:
        return info['key'], 'no-files'
    t0 = time.time()
    f = HttpFile(url)
    pf = pq.ParquetFile(f)
    col = 'text'
    parts, total = [], 0
    for rg in range(pf.metadata.num_row_groups):
        for text in pf.read_row_group(rg, columns=[col]).column(col).to_pylist():
            if text:
                parts.append(text)
                total += len(text.encode('utf-8'))
        if total >= TARGET:
            break
    full = '\n'.join(parts)
    b = full.encode('utf-8')
    if len(b) > TARGET:
        full = b[:TARGET].decode('utf-8', errors='ignore')
    open(path, 'w', encoding='utf-8', newline='').write(full)
    return info['key'], 'ok %.0fs %.1fMB fetched %d docs' % (time.time() - t0, f.bytes_fetched / MB, len(parts))


def cmd_fetch(a):
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    langs = languages(a.natural_n)
    todo = [l for l in langs if not os.path.exists(os.path.join(SAMPLE_DIR, l['key'] + '.txt'))]
    print('languages: %d (to fetch: %d)' % (len(langs), len(todo)), flush=True)
    fail = []
    with ThreadPoolExecutor(a.workers) as ex:
        for key, msg in ex.map(fetch_sample, todo):
            print('  %-10s %s' % (key, msg), flush=True)
            if msg.startswith('no-files') or msg.startswith('fail'):
                fail.append(key)
    print('done; failed: %s' % fail)


def load_ref():
    ref = {}
    for n in REF_TOKENIZERS:
        p = os.path.join(REF_DIR, 'data', 'results', n + '.json')
        if os.path.exists(p):
            ref[n] = json.load(open(p, encoding='utf-8'))
    return ref


def cmd_eval(a):
    import tiktoken
    from openashvoc2.tokenizer import OpenASHVoc2
    ref = load_ref()
    langs = languages(a.natural_n)
    ours = {}
    for name in a.artifacts.split(','):
        if name:
            ours[name] = OpenASHVoc2(os.path.join(C.ARTIFACTS, name))
    ours['o200k (reproduced)'] = tiktoken.get_encoding('o200k_base')
    rows = []
    for L in langs:
        p = os.path.join(SAMPLE_DIR, L['key'] + '.txt')
        if not os.path.exists(p):
            continue
        text = open(p, encoding='utf-8', newline='').read()
        nb = len(text.encode('utf-8'))
        r = dict(L)
        r['bytes'] = nb
        r['bpt'] = {}
        for name, tok in ours.items():
            t0 = time.time()
            ids = tok.encode(text)
            r['bpt'][name] = nb / max(1, len(ids))
            r.setdefault('secs', {})[name] = time.time() - t0
        # 自检 1：公布结果里的 300 字节摘录是否在我们样本的同一偏移处
        chk = {}
        for n, j in ref.items():
            lg = (j.get('languages') or {}).get(L['key'])
            if not lg:
                continue
            m = lg['metrics']
            s = lg.get('sample') or {}
            off, smp = s.get('byte_offset'), s.get('text')
            hit = None
            if isinstance(off, int) and isinstance(smp, str) and smp:
                ours_bytes = text.encode('utf-8')
                window = ours_bytes[max(0, off - 4):off + len(smp.encode('utf-8')) + 4].decode('utf-8', 'ignore')
                hit = smp[:60] in window
            chk[n] = {'published': m['bytes_per_token'], 'tokens': m['total_tokens'], 'excerpt_hit': hit,
                      'total_bytes': m.get('total_bytes')}
        r['ref'] = chk
        rows.append(r)
        pub = chk.get('gpt-oss', {}).get('published')
        print('%-10s %6.1fs  ours %s | o200k(repro) %.3f | published gpt-oss %s | excerpt %s' % (
            L['key'], max(r['secs'].values()), ' '.join('%s %.3f' % (k, v) for k, v in r['bpt'].items() if '(repro)' not in k),
            r['bpt']['o200k (reproduced)'], ('%.3f' % pub) if pub else '-', {n: v['excerpt_hit'] for n, v in chk.items()}),
            flush=True)
    json.dump(rows, open(os.path.join(C.RESULTS, 'public_bench.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved results/public_bench.json (%d languages)' % len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fetch', 'eval', 'report'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--natural-n', type=int, default=99)
    ap.add_argument('--artifacts', default='u16_ml,v131072_ml')
    a = ap.parse_args()
    if a.cmd == 'fetch':
        cmd_fetch(a)
    elif a.cmd == 'eval':
        cmd_eval(a)
    else:
        import s09b_public_report
        s09b_public_report.main()


if __name__ == '__main__':
    main()
