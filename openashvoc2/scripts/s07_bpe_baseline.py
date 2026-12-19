# -*- coding: utf-8 -*-
"""s07_bpe_baseline.py — 等预算对照：在同一份统计语料（同一套权重）上训练 ByteLevel BPE，
词表大小取 6,400 / 32,768 / 65,536 / 131,072，在与 OpenASHVoc2 相同的留出集上评测。

tiktoken 的 cl100k / o200k 是在别的语料（英文为主、规模大得多）上训练的，拿它们比并不"等数据、等预算"；
这里的 BPE 与 OpenASHVoc2 看到的是同一批字符、同一套权重，是更公平的基线。
用法：  .venv\\Scripts\\python.exe scripts\\s07_bpe_baseline.py [--sizes 6400,32768,65536,131072] [--chars 80000000]
产物：artifacts/bpe<size>/tokenizer.json + results/eval_bpe<size>.json（与 s05 的格式相同，summarize.py 会自动纳入）
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
# cl100k 风格的预切分（GPT-4 同款）：数字最多 3 位一组，标点串 + 其后的换行是一个预 token，空白串单独成 token
PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""


def sample_corpus(total, weights):
    """按权重从各来源的第一个 shard 里顺序取字符，拼成训练文本。"""
    os.makedirs(C.DATA, exist_ok=True)
    path = os.path.join(C.DATA, 'bpe_train.txt')
    W = sum(weights.values())
    parts = []
    for s, w in weights.items():
        if w <= 0:
            continue
        need = int(total * w / W)
        got = 0
        for p in C.stat_shards(s)[:4]:
            if got >= need:
                break
            for d in C.iter_jsonl(p):
                t = d['text']
                if got >= need:
                    break
                parts.append(t[:need - got])
                got += min(len(t), need - got)
        print('  %-10s %d chars' % (s, got), flush=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))
    return path


def evaluate(tok, name, V, suffix='', weights='default'):
    out = {'vocab': V, 'desc': 'ByteLevel BPE %s（同语料、%s 权重训练）' % (format(V, ','), weights), 'load_s': 0.0, 'sets': {}}
    for s in C.eval_sets():
        docs = C.read_docs(C.eval_path(s))
        t0 = time.perf_counter()
        encs = tok.encode_batch(docs)
        dt = time.perf_counter() - t0
        ntok = sum(len(e.ids) for e in encs)
        nchar = sum(len(d) for d in docs)
        nbytes = sum(len(d.encode('utf-8')) for d in docs)
        lossless = sum(1 for e, d in zip(encs[:400], docs[:400]) if tok.decode(e.ids) == d)
        out['sets'][s] = {'docs': len(docs), 'chars': nchar, 'bytes': nbytes, 'tokens': ntok,
                          'bytes_per_token': nbytes / max(1, ntok), 'chars_per_token': nchar / max(1, ntok),
                          'tokens_per_char': ntok / max(1, nchar), 'lossless': lossless / max(1, min(400, len(docs))),
                          'Mchars_per_s': nchar / dt / 1e6, 'encode_s': dt, 'H1_bits': 0.0, 'id_space_util': 0.0, 'bytes_per_id_bit': 0.0}
        print('  bpe%-7s %-10s bytes/token %.3f  chars/token %.3f  lossless %.1f%%  %.2f M字/s' % (
            V, s, nbytes / ntok, nchar / ntok, 100 * lossless / max(1, min(400, len(docs))), nchar / dt / 1e6), flush=True)
    sets = list(out['sets'])
    zh = [s for s in sets if s.startswith('zh') or s == 'mm_tail']
    allb = sum(out['sets'][s]['bytes'] for s in sets)
    alltt = sum(out['sets'][s]['tokens'] for s in sets)
    zb = sum(out['sets'][s]['bytes'] for s in zh)
    zt = sum(out['sets'][s]['tokens'] for s in zh)
    out['agg'] = {'all_bytes_per_token': allb / alltt, 'zh_bytes_per_token': zb / zt,
                  'all_chars_per_token': sum(out['sets'][s]['chars'] for s in sets) / alltt,
                  'zh_chars_per_token': sum(out['sets'][s]['chars'] for s in zh) / zt}
    json.dump(out, open(os.path.join(C.RESULTS, 'eval_bpe%d%s.json' % (V, suffix)), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


def minimind_like(V=6400):
    """MiniMind 式分词器的仿真（MiniMind 的分词器就是 jieba 词级 + 6,400 词表，没有代理词表、没有子词）：
    rjieba 切词 → 词在词表里 1 个 token；否则逐字符（字符在词表里 1 个 token，否则 unk）。
    词表 = 出现过的单字符 + 按加权频次取前若干个词，凑满 V。"""
    import pickle
    from openashvoc2.subword import script_of
    from openashvoc2.segment import Segmenter
    raw = pickle.load(open(os.path.join(C.RESULTS, 'raw_unigram.pkl'), 'rb'))
    W = sum(C.DEFAULT_WEIGHTS.values())
    f = {}
    for s, c in raw['counts'].items():
        w = C.DEFAULT_WEIGHTS.get(s, 0.0) / W
        if w <= 0:
            continue
        k = w / raw['chars'][s]
        for u, n in c.items():
            f[u] = f.get(u, 0.0) + k * n
    units = sorted((u for u in f if len(u) <= 12), key=lambda u: -f[u])
    vocab = set(units[:V - 2])
    chars = [u for u in vocab if len(u) == 1]
    words = [u for u in vocab if len(u) >= 2]
    unk = len(vocab)
    seg = Segmenter()

    def encode(t):
        out = []
        for u in seg.cut(t):
            if u in vocab:
                out.append(1)
            else:
                for ch in u:
                    out.append(1 if ch in vocab else unk)
        return out
    print('minimind_like：按频次取前 %d 个单元 = 字符 %d + 词 %d' % (len(vocab), len(chars), len(words)), flush=True)
    out = {'vocab': len(vocab) + 1, 'desc': 'MiniMind 式（jieba 词级，%d 词表，无代理词表）' % V, 'load_s': 0.0, 'sets': {}}
    for s in C.eval_sets():
        docs = C.read_docs(C.eval_path(s))
        t0 = time.perf_counter()
        ntok = sum(len(encode(d)) for d in docs)
        dt = time.perf_counter() - t0
        nchar = sum(len(d) for d in docs)
        nbytes = sum(len(d.encode('utf-8')) for d in docs)
        out['sets'][s] = {'docs': len(docs), 'chars': nchar, 'bytes': nbytes, 'tokens': ntok,
                          'bytes_per_token': nbytes / max(1, ntok), 'chars_per_token': nchar / max(1, ntok),
                          'tokens_per_char': ntok / max(1, nchar), 'lossless': 0.0,
                          'Mchars_per_s': nchar / dt / 1e6, 'encode_s': dt, 'H1_bits': 0.0, 'id_space_util': 0.0, 'bytes_per_id_bit': 0.0}
        print('  minimind_like %-10s bytes/token %.3f  chars/token %.3f  %.2f M字/s' % (
            s, nbytes / ntok, nchar / ntok, nchar / dt / 1e6), flush=True)
    sets = list(out['sets'])
    zh = [x for x in sets if x.startswith('zh') or x == 'mm_tail']
    out['agg'] = {'all_bytes_per_token': sum(out['sets'][x]['bytes'] for x in sets) / sum(out['sets'][x]['tokens'] for x in sets),
                  'zh_bytes_per_token': sum(out['sets'][x]['bytes'] for x in zh) / sum(out['sets'][x]['tokens'] for x in zh),
                  'all_chars_per_token': sum(out['sets'][x]['chars'] for x in sets) / sum(out['sets'][x]['tokens'] for x in sets),
                  'zh_chars_per_token': sum(out['sets'][x]['chars'] for x in zh) / sum(out['sets'][x]['tokens'] for x in zh)}
    json.dump(out, open(os.path.join(C.RESULTS, 'eval_minimind_like.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', default='6400,32768,65536,131072')
    ap.add_argument('--chars', type=int, default=80_000_000)
    ap.add_argument('--weights', default='default', help='default / bilingual / multilingual / JSON')
    ap.add_argument('--suffix', default='', help='产物与结果文件名的后缀（如 _ml），不同权重的基线互不覆盖')
    ap.add_argument('--minimind-like', action='store_true', help='先评测 MiniMind 式分词器的仿真')
    a = ap.parse_args()
    if a.minimind_like:
        minimind_like(6400)
    if not a.sizes or not any(x.strip().isdigit() for x in a.sizes.split(',')):
        return
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, Regex
    weights = (C.preset_weights(a.weights) if (a.weights == 'default' or a.weights in C.WEIGHT_PRESETS)
               else json.loads(a.weights))
    t0 = time.time()
    path = sample_corpus(a.chars, weights)
    print('训练文本 %s（%d 字符，%.0fs）' % (path, os.path.getsize(path), time.time() - t0), flush=True)
    for size in [int(x) for x in a.sizes.split(',') if x and x.strip().isdigit()]:
        t0 = time.time()
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PAT), behavior='isolated'),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        tok.decoder = decoders.ByteLevel()
        tok.train([path], trainers.BpeTrainer(vocab_size=size, special_tokens=[], show_progress=False,
                                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        d = os.path.join(C.ARTIFACTS, 'bpe%d%s' % (size, a.suffix))
        os.makedirs(d, exist_ok=True)
        tok.save(os.path.join(d, 'tokenizer.json'))
        print('BPE %s：训练 %.0fs，词表 %d' % (format(size, ','), time.time() - t0, tok.get_vocab_size()), flush=True)
        evaluate(tok, size, tok.get_vocab_size(), a.suffix, a.weights)
    os.remove(path)


if __name__ == '__main__':
    main()
