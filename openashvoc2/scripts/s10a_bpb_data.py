# -*- coding: utf-8 -*-
"""s10a_bpb_data.py — BPB（每字节比特数）训练对照实验的数据准备。

问题：压缩率高不等于对语言模型友好。这里固定模型结构、训练数据（同一批文档、同样的顺序）、训练步数，
只换分词器，比较留出文本上的 BPB = ΣNLL / (Σ UTF-8 字节 × ln2)（与仓库 eval_bpb.py 同一个口径）。

数据
  * LM 训练池 data/bpb/train_docs.jsonl：与统计语料（词表来源）、12 个留出集都不重叠的新切片
      zh_ufw    Ultra-FineWeb zh part-002 row group 1 起      （统计：part-001 RG0-2；留出：part-002 RG0 每 20 篇取 1）
      en_ufw    Ultra-FineWeb en part-0001 row group 2 起     （统计：RG0；留出：RG1 每 40 篇取 1）
      zh_wiki   中文维基 file-02 row group 150-199            （统计：RG0-149；留出：RG200 起）
      zh_mm     minimind pretrain 第 700,000 行起             （统计：0-20 万 + 作文区偶数行；留出：20-70 万）
      zh_sft    minimind sft 第 50,000-100,000 行             （统计：0-5 万；留出：10-14 万）
      code_stack 统计语料的 shard（文件级 4/5；留出集是另外的 1/5）——代码没有别的切片可用
    文档按 src 配比取够字符数后整体洗牌（固定种子），之后所有分词器读同一份文档、同一个顺序 → 看到的字节完全相同。
  * 评测（与分词器无关的原文）：仓库的 bpb_set.jsonl（512 篇，UFW-zh part-010）+ 12 个留出集各取前 ~120 万字符。
  * 每个分词器输出：data/bpb/train_<tok>.npy（uint32 token 流，文档直接拼接，与 tokenize_corpus.py 相同）、
    data/bpb/eval_<tok>.npz（逐篇的 id、长度、字节数）、data/bpb/meta_<tok>.json。

分词器：legacy / voc2:<profile> / bpe:<size>[_ml]（s07 的同语料 BPE）/ minimind / o200k / cl100k
用法：  .venv\\Scripts\\python.exe scripts\\s10a_bpb_data.py [--tokenizers legacy,voc2:legacy23k,...] [--skip-pool]
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openashvoc2 import corpus as C  # noqa: E402
from s01_sample_corpus import take, mm_lines, sft_texts  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
BPB = os.path.join(C.DATA, 'bpb')
POOL = os.path.join(BPB, 'train_docs.jsonl')
BPB_SET = r'F:\OpenASH_data\bpb_set.jsonl'
SEED = 2024
MAX_DOC = 16_384
EVAL_CHARS = 40_000          # 每个留出集取前 4 万字符：评测的前向没有反向传播，大词表下每个评测点大约相当于 5 个训练 step，再大就不划算
BPBSET_STRIDE = 4            # 仓库的 bpb_set（512 篇）每 4 篇取 1
# 训练池的来源与字符数（约 9,000 万字符 ≈ 2.6 亿字节；中文约 53%，英文 28%，代码 13%）
POOL_CFG = [('zh_ufw', 30_000_000), ('en_ufw', 25_000_000), ('zh_mm', 10_000_000), ('zh_sft', 5_000_000),
            ('zh_wiki', 8_000_000), ('code_stack', 12_000_000)]
DEFAULT_TOKENIZERS = 'legacy,voc2:legacy23k,voc2:v6400,voc2:u16_ml,voc2:u16,voc2:v131072_ml,bpe:6400,minimind,bpe:65536_ml,bpe:131072_ml,o200k,cl100k'


def tok_key(name):
    return name.replace(':', '_')


def load_tokenizer(name):
    """返回 (encode(str)->list[int], V, 说明)。在 s05 的基础上加同语料 BPE（bpe:<size><suffix>）和 MiniMind 官方分词器。"""
    import s05_evaluate
    if name.startswith('bpe:'):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(C.ARTIFACTS, 'bpe' + name[4:], 'tokenizer.json'))
        return (lambda t: tok.encode(t).ids), tok.get_vocab_size(), 'ByteLevel BPE %s（同语料同预算）' % name[4:]
    if name == 'minimind':
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(C.DATA, 'ext', 'minimind', 'hf_v2_tokenizer.json'))
        return (lambda t: tok.encode(t, add_special_tokens=False).ids), tok.get_vocab_size(), 'MiniMind2-V 官方分词器'
    if name.startswith('exp:'):                       # 实验用的改道分词器（s13_exp_tokenizer.py），产物不变、只改尾部的编码路线
        import s13_exp_tokenizer
        obj, _ = s13_exp_tokenizer.load(name)
        return obj.encode, obj.vocab_size, '实验改道 %s' % name
    obj, V, desc, _ = s05_evaluate.load_tokenizer(name)
    return obj.encode, V, desc


# ---------------------------------------------------------------------- 训练池
def source_docs(src):
    """按固定顺序产出某一来源的新切片。"""
    import pyarrow.parquet as pq
    if src == 'zh_ufw':
        pf = pq.ParquetFile(os.path.join(C.UFW_DIR, 'ultrafineweb-zh-part-002-of-256.parquet'))
        for rg in range(1, pf.metadata.num_row_groups):
            yield from pf.read_row_group(rg, columns=['content']).column('content').to_pylist()
    elif src == 'en_ufw':
        pf = pq.ParquetFile(os.path.join(C.DATA, 'ext', 'ufw_en_part0001.parquet'))
        for rg in range(2, pf.metadata.num_row_groups):
            yield from pf.read_row_group(rg, columns=['content']).column('content').to_pylist()
    elif src == 'zh_wiki':
        pf = pq.ParquetFile(os.path.join(C.DATA, 'ext', 'zhwiki_20231101_train-00002.parquet'))
        for rg in range(150, 200):
            t = pf.read_row_group(rg, columns=['title', 'text'])
            yield from (a + '\n' + b for a, b in zip(t.column('title').to_pylist(), t.column('text').to_pylist()))
    elif src == 'zh_mm':
        pre = os.path.join(C.MINIMIND, 'pretrain_t2t_mini.jsonl')
        yield from take(mm_lines(pre), 700_000, 1_105_107)
    elif src == 'zh_sft':
        yield from sft_texts(os.path.join(C.MINIMIND, 'sft_t2t_mini.jsonl'), 50_000, 100_000)
    elif src == 'code_stack':
        for p in sorted(C.stat_shards('code_stack')):
            yield from C.read_docs(p)
    else:
        raise ValueError(src)


def build_pool():
    os.makedirs(BPB, exist_ok=True)
    docs, man = [], {}
    for src, need in POOL_CFG:
        got = n = 0
        for t in source_docs(src):
            if got >= need:
                break
            if not t:
                continue
            t = t[:MAX_DOC]
            docs.append((src, t))
            got += len(t)
            n += 1
        man[src] = {'chars': got, 'docs': n, 'target_chars': need}
        print('  pool %-10s docs %7d  chars %10d' % (src, n, got), flush=True)
    random.Random(SEED).shuffle(docs)
    tmp = POOL + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        for src, t in docs:
            f.write(json.dumps({'src': src, 'text': t}, ensure_ascii=False))
            f.write('\n')
    os.replace(tmp, POOL)
    info = {'seed': SEED, 'max_doc': MAX_DOC, 'docs': len(docs), 'chars': sum(v['chars'] for v in man.values()),
            'bytes': sum(len(t.encode('utf-8')) for _, t in docs), 'sources': man}
    json.dump(info, open(os.path.join(BPB, 'pool_manifest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('训练池：%d 篇 / %d 字符 / %.0f MB' % (info['docs'], info['chars'], info['bytes'] / 2**20), flush=True)


# ---------------------------------------------------------------------- 评测集
def eval_groups():
    """与分词器无关的原文：[(组名, [文本], 每篇字节数)]。固定抽样，所有分词器、所有评测点用同一批文档。"""
    groups = []
    docs = [json.loads(l)['text'] for l in open(BPB_SET, encoding='utf-8')][::BPBSET_STRIDE]
    groups.append(('bpbset', docs))
    for s in C.eval_sets():
        if s.startswith('ml_'):
            continue           # 26 个多语言留出集是给 _xl / 公开基准用的；BPB 对照沿用原来 12 个留出集 + bpbset（与 12-19 的基线数据一致）
        docs, got = [], 0
        for d in C.read_docs(C.eval_path(s)):
            if got >= EVAL_CHARS:
                break
            docs.append(d)
            got += len(d)
        groups.append((s, docs))
    return groups


# ---------------------------------------------------------------------- 主流程
def run(name, groups, eval_only=False):
    import numpy as np
    enc, V, desc = load_tokenizer(name)
    key = tok_key(name)
    t0 = time.time()
    os.makedirs(BPB, exist_ok=True)
    mpath = os.path.join(BPB, 'meta_%s.json' % key)
    if eval_only:
        meta = json.load(open(mpath, encoding='utf-8'))
        meta['eval'] = {}
    else:
        chunks, n, nbytes, nchar, ndocs = [], 0, 0, 0, 0
        for d in C.iter_jsonl(POOL):
            t = d['text']
            e = enc(t)
            chunks.append(np.asarray(e, dtype=np.uint32))
            n += len(e)
            nbytes += len(t.encode('utf-8'))
            nchar += len(t)
            ndocs += 1
        ids = np.concatenate(chunks)
        del chunks
        ids.tofile(os.path.join(BPB, 'train_%s.npy' % key))
        meta = {'tokenizer': name, 'desc': desc, 'vocab': V, 'pool_docs': ndocs,
                'train_tokens': int(len(ids)), 'train_bytes': nbytes, 'train_chars': nchar,
                'bytes_per_token': nbytes / max(1, len(ids)), 'chars_per_token': nchar / max(1, len(ids)),
                'encode_s': round(time.time() - t0, 1), 'eval': {}}
        del ids
    arrays = {}
    lossless = {'ok': 0, 'n': 0}
    for g, texts in groups:
        flat, lens, by = [], [], []
        for t in texts:
            e = enc(t)
            flat.extend(e)
            lens.append(len(e))
            by.append(len(t.encode('utf-8')))
        arrays[g + '__ids'] = np.asarray(flat, dtype=np.uint32)
        arrays[g + '__lens'] = np.asarray(lens, dtype=np.int32)
        arrays[g + '__bytes'] = np.asarray(by, dtype=np.int32)
        meta['eval'][g] = {'docs': len(texts), 'tokens': int(sum(lens)), 'bytes': int(sum(by))}
        if g == 'bpbset':
            dec = load_decoder(name)
            if dec is not None:
                off = 0
                for t, L in zip(texts, lens):
                    lossless['n'] += 1
                    lossless['ok'] += int(dec(arrays[g + '__ids'][off:off + L].tolist()) == t)
                    off += L
    np.savez(os.path.join(BPB, 'eval_%s.npz' % key), **arrays)
    meta['lossless_bpbset'] = '%d/%d' % (lossless['ok'], lossless['n'])
    json.dump(meta, open(mpath, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('%-18s V %-7d train %d tokens / %.1f MB（%.3f 字节/token）| 评测 %d 组 / %d tokens | 回灌 %s | %.0fs' % (
        name, V, meta['train_tokens'], meta['train_bytes'] / 2**20, meta['bytes_per_token'], len(groups),
        sum(v['tokens'] for v in meta['eval'].values()), meta['lossless_bpbset'], time.time() - t0), flush=True)
    del enc


def load_decoder(name):
    try:
        import s05_evaluate
        if name.startswith('bpe:') or name == 'minimind':
            from tokenizers import Tokenizer
            p = (os.path.join(C.ARTIFACTS, 'bpe' + name[4:], 'tokenizer.json') if name.startswith('bpe:')
                 else os.path.join(C.DATA, 'ext', 'minimind', 'hf_v2_tokenizer.json'))
            tok = Tokenizer.from_file(p)
            return lambda i: tok.decode(i)
        if name.startswith('exp:'):
            import s13_exp_tokenizer
            obj, _ = s13_exp_tokenizer.load(name)
            return obj.decode
        obj, _, _, _ = s05_evaluate.load_tokenizer(name)
        return obj.decode
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizers', default=DEFAULT_TOKENIZERS)
    ap.add_argument('--skip-pool', action='store_true', help='训练池已存在时不重建')
    ap.add_argument('--eval-only', action='store_true', help='只重做评测集的 token（训练池与训练 token 流不动）')
    a = ap.parse_args()
    if a.eval_only:
        assert os.path.exists(POOL), '先跑一次完整流程生成训练池'
    elif a.skip_pool and os.path.exists(POOL):
        info = json.load(open(os.path.join(BPB, 'pool_manifest.json'), encoding='utf-8'))
        print('训练池已存在：%d 篇 / %d 字符' % (info['docs'], info['chars']), flush=True)
    else:
        build_pool()
    groups = eval_groups()
    print('评测组：%s' % ', '.join('%s(%d 篇)' % (g, len(t)) for g, t in groups), flush=True)
    for name in [x for x in a.tokenizers.split(',') if x]:
        run(name, groups, a.eval_only)


if __name__ == '__main__':
    main()
