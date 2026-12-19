# -*- coding: utf-8 -*-
"""s01d_ml_sources.py — 把 s00d_fetch_fw2.py 取来的 97 种语言（FineWeb-2）按文字归并成统计语料来源，并切出留出集。

来源（data/stats/<name>/sh*.jsonl，写进 data/manifest.json 的 stats）：
    lat    拉丁字母 51 种语言（德 / 西 / 法 / 意 / 葡 / 波 / 荷 / 土 / 越 / 印尼 ……，英文除外）共用一张 latin 子词表
    cyr2   俄文以外的西里尔文 11 种（乌克兰 / 保加利亚 / 塞尔维亚 / 哈萨克 / 马其顿 / 白俄 ……；俄文仍是来源 ru）
    arab   阿拉伯文 8 种（标准阿拉伯语 / 波斯 / 乌尔都 / 摩洛哥 / 埃及 / 普什图 / 库尔德 ……）
    deva   天城文 4 种（印地 / 马拉地 / 尼泊尔 …）
    其余每种文字一个来源：jpn kor tha ell heb ben tam kat mal tel kan mya guj khm sin hye pan ory lao amh bod div
每种语言按固定种子洗牌后，末尾约 10%（至少 6 万字符）留作留出集（data/eval_ml_<来源>.jsonl：每种语言取前 3 万字符），
与公开基准（每种语言开头 2 MiB）也不重叠。这些留出集用来看"调权重时有没有把某种文字调坏"，公开基准仍是最终评测。
用法：  .venv\\Scripts\\python.exe scripts\\s01d_ml_sources.py [--shards 16]
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ML_DIR = os.path.join(C.DATA, 'stats_ml')
SEED = 2024
MAX_DOC = 100_000
SCRIPT_SRC = {'Latn': 'lat', 'Cyrl': 'cyr2', 'Arab': 'arab', 'Deva': 'deva',
              'Jpan': 'jpn', 'Hang': 'kor', 'Thai': 'tha', 'Grek': 'ell', 'Hebr': 'heb', 'Beng': 'ben', 'Taml': 'tam',
              'Geor': 'kat', 'Mlym': 'mal', 'Telu': 'tel', 'Knda': 'kan', 'Mymr': 'mya', 'Gujr': 'guj', 'Khmr': 'khm',
              'Sinh': 'sin', 'Armn': 'hye', 'Guru': 'pan', 'Orya': 'ory', 'Laoo': 'lao', 'Ethi': 'amh', 'Tibt': 'bod', 'Thaa': 'div'}
SKIP = {'cmn-Hani', 'eng-Latn', 'rus-Cyrl'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', type=int, default=16)
    a = ap.parse_args()
    man = json.load(open(os.path.join(C.DATA, 'manifest.json'), encoding='utf-8'))
    ml = json.load(open(os.path.join(ML_DIR, 'manifest.json'), encoding='utf-8'))
    train = {}                     # src -> [text]
    held = {}                      # src -> [(lang_key, text)]
    langs_of = {}                  # src -> [lang_key]
    for key, info in sorted(ml.items()):
        if key in SKIP:
            continue
        src = SCRIPT_SRC.get(info.get('script'))
        if src is None:
            print('  跳过 %s（文字 %s 不在归并表里）' % (key, info.get('script')))
            continue
        docs = [d['text'][:MAX_DOC] for d in C.iter_jsonl(os.path.join(ML_DIR, key + '.jsonl')) if d.get('text')]
        random.Random(SEED).shuffle(docs)
        n_hold, ch = 0, 0
        while n_hold < len(docs) // 10 or ch < 60_000:
            if n_hold >= len(docs):
                break
            ch += len(docs[-1 - n_hold])
            n_hold += 1
        held.setdefault(src, []).extend((key, t) for t in docs[len(docs) - n_hold:])
        train.setdefault(src, []).extend(docs[:len(docs) - n_hold])
        langs_of.setdefault(src, []).append(key)
        print('  %-10s → %-5s %5d 篇 / %7.1f MB   （留出 %d 篇）' % (key, src, len(docs), sum(len(t.encode('utf-8')) for t in docs) / 2**20, n_hold), flush=True)
    for src in sorted(train):
        docs = train[src]
        random.Random(SEED + 1).shuffle(docs)
        d = os.path.join(C.DATA, 'stats', src)
        os.makedirs(d, exist_ok=True)
        for old in os.listdir(d):
            os.remove(os.path.join(d, old))
        for w in range(a.shards):
            C.write_jsonl(os.path.join(d, 'sh%02d.jsonl' % w), docs[w::a.shards])
        man['stats'][src] = {'docs': len(docs), 'chars': sum(len(t) for t in docs), 'shards': a.shards,
                             'note': 'FineWeb-2 %d 种语言：%s' % (len(langs_of[src]), ' '.join(langs_of[src]))}
        # 留出集：每种语言取前 3 万字符
        ev, got = [], {}
        for key, t in held[src]:
            if got.get(key, 0) >= 30_000:
                continue
            ev.append(t)
            got[key] = got.get(key, 0) + len(t)
        C.write_jsonl(C.eval_path('ml_' + src), ev)
        man['eval']['ml_' + src] = {'docs': len(ev), 'chars': sum(len(t) for t in ev), 'path': C.eval_path('ml_' + src),
                                    'note': 'FineWeb-2 留出（每种语言 3 万字符）：%s' % ' '.join(sorted(set(k for k, _ in held[src])))}
        print('来源 %-5s：%d 种语言 / %d 篇 / %.1f MB；留出集 %d 篇 / %.2f MB' % (
            src, len(langs_of[src]), len(docs), sum(len(t.encode('utf-8')) for t in docs) / 2**20, len(ev),
            sum(len(t.encode('utf-8')) for t in ev) / 2**20), flush=True)
    json.dump(man, open(os.path.join(C.DATA, 'manifest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('manifest: stats 来源 %d 个，留出集 %d 个' % (len(man['stats']), len(man['eval'])))


if __name__ == '__main__':
    main()
