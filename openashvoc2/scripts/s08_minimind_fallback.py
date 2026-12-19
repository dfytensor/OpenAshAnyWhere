# -*- coding: utf-8 -*-
"""s08_minimind_fallback.py — MiniMind 官方分词器：结构剖析 + 单独压缩率 + 接到 OpenASHVoc2 后面当兜底的效果估算。

数据：data/ext/minimind/hf_v2_tokenizer.json（HuggingFace jingyaogong/MiniMind2-V，经 hf-mirror 抓取）
用法：  .venv\\Scripts\\python.exe scripts\\s08_minimind_fallback.py [artifact=u16_bi0] [--out results/minimind_fallback.md]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.subword import script_of  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
MM = os.path.join(C.DATA, 'ext', 'minimind')


def struct(tok, path):
    raw = json.load(open(path, encoding='utf-8'))
    m = raw.get('model', {})
    v = {s: i for s, i in tok.get_vocab().items() if isinstance(i, int)}
    inv = {i: s for s, i in v.items()}
    lines = []
    lines.append('model.type = %s；词表 %d；merges %d 条；pre_tokenizer = %s；decoder = %s；added_tokens = %d' % (
        m.get('type'), len(v), len(m.get('merges', [])), json.dumps(raw.get('pre_tokenizer'), ensure_ascii=False)[:300],
        json.dumps(raw.get('decoder'), ensure_ascii=False)[:200], len(raw.get('added_tokens', []))))
    n_ascii_alpha = sum(1 for s in v if s.isascii() and any(c.isalpha() for c in s))
    n_multi_en = sum(1 for s in v if s.isascii() and len(s) >= 2 and s.isalpha())
    n_single = sum(1 for s in v if len(s) == 1)
    n_bylevel = sum(1 for s in v if 'Ġ' in s or 'Ċ' in s)
    lines.append('词表构成：单字符 %d｜ASCII 含字母 %d（其中多字母英文词 %d）｜ByteLevel 记号（Ġ/Ċ）%d' % (
        n_single, n_ascii_alpha, n_multi_en, n_bylevel))
    ids = sorted(v.values())
    lines.append('id 0–40：' + ' | '.join(repr(inv[i]) for i in ids[:40]))
    lines.append('id 1000–1020：' + ' | '.join(repr(inv[i]) for i in ids[1000:1020]))
    lines.append('id 3000–3020：' + ' | '.join(repr(inv[i]) for i in ids[3000:3020]))
    lines.append('末尾 30：' + ' | '.join(repr(inv[i]) for i in ids[-30:]))
    return lines, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('artifact', nargs='?', default='u16_bi0')
    ap.add_argument('--tok', default=os.path.join(MM, 'hf_v2_tokenizer.json'))
    ap.add_argument('--out', default=os.path.join(C.RESULTS, 'minimind_fallback.md'))
    a = ap.parse_args()
    if a.out:
        sys.stdout = open(a.out, 'w', encoding='utf-8')
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    lines, raw = struct(tok, a.tok)
    print('# MiniMind 官方分词器实测\n')
    print('文件：`%s`\n' % a.tok)
    for l in lines:
        print(l)
    cfg_p = os.path.join(MM, 'hf_v2_tokenizer_config.json')
    if os.path.exists(cfg_p):
        cfg = json.load(open(cfg_p, encoding='utf-8'))
        keep = {k: cfg[k] for k in ('tokenizer_class', 'model_max_length', 'unk_token', 'pad_token', 'eos_token', 'bos_token') if k in cfg}
        print('\ntokenizer_config：`%s`\n' % json.dumps(keep, ensure_ascii=False))
    unk_id = None
    v = tok.get_vocab()
    for name in ('<unk>', '<|unk|>', '[UNK]', '<unk|>'):
        if name in v:
            unk_id = v[name]
    print('unk id：', unk_id)
    print('\n## 切分样例\n')
    for s in ['The quick brown fox jumps over the lazy dog. Counterintuitively, this works.',
              'RWKV模型的推理显存占用比同规模Transformer低很多',
              'def binary_search(arr, x): return self.hidden_size',
              '人工智能是计算机科学的一个分支。', '2024-01-01 node.js self-attention', 'Привет мир']:
        e = tok.encode(s)
        toks = [t for t in e.tokens]
        print('`%s`\n\n→ %d token：%s\n' % (s, len(e.ids), ' | '.join(repr(t) for t in toks)))

    # ---------------- 单独压缩率 ----------------
    print('## 单独使用的压缩率（与 OpenASHVoc2 同一批留出集）\n')
    print('| 留出集 | 字符 | token | bytes/token | chars/token | 无损 |')
    print('|---|---|---|---|---|---|')
    res = {}
    for s in C.eval_sets():
        docs = C.read_docs(C.eval_path(s))
        encs = tok.encode_batch(docs)
        ntok = sum(len(e.ids) for e in encs)
        nchar = sum(len(d) for d in docs)
        nbytes = sum(len(d.encode('utf-8')) for d in docs)
        lossless = sum(1 for e, d in zip(encs[:300], docs[:300]) if tok.decode(e.ids) == d)
        res[s] = (nchar, ntok, nbytes, lossless)
        print('| %s | %d | %d | %.3f | %.3f | %d/300 |' % (s, nchar, ntok, nbytes / ntok, nchar / ntok, lossless))
    tot_c = sum(r[0] for r in res.values())
    tot_t = sum(r[1] for r in res.values())
    tot_b = sum(r[2] for r in res.values())
    print('| **全部** | %d | %d | **%.3f** | **%.3f** | |' % (tot_c, tot_t, tot_b / tot_t, tot_c / tot_t))
    zh = [s for s in res if s.startswith('zh') or s == 'mm_tail']
    print('\n中文混合：**%.3f bytes/token，%.3f 字/token**' % (
        sum(res[s][2] for s in zh) / sum(res[s][1] for s in zh), sum(res[s][0] for s in zh) / sum(res[s][1] for s in zh)))

    # ---------------- 当兜底 ----------------
    from openashvoc2.tokenizer import OpenASHVoc2
    voc = OpenASHVoc2(os.path.join(C.ARTIFACTS, a.artifact))
    print('\n## 接到 OpenASHVoc2 `%s` 后面当兜底（估算）\n' % a.artifact)
    print('规则：单元在头部/热区 → 照旧；否则在"现有路线（2/3 码或子词）"与"MiniMind 子词切分"之间取 token 少的；MiniMind 切分含 unk 则不可用。\n')
    print('| 留出集 | 现有 token | +MiniMind 兜底 | 变化 | MiniMind 兜底胜出的单元数 |')
    print('|---|---|---|---|---|')
    wins_all = Counter()
    for s in C.eval_sets():
        docs = C.read_docs(C.eval_path(s))
        n0 = n1 = 0
        wins = 0
        for d in docs:
            units = voc.seg.cut(d)
            for u in units:
                if u in voc._enc:
                    k = len(voc._ids_of(u))
                    n0 += k
                    n1 += k
                    continue
                ours = len(voc.encode(u))
                e = tok.encode(u)
                mm = len(e.ids) if (unk_id is None or unk_id not in e.ids) and tok.decode(e.ids) == u else None
                n0 += ours
                if mm is not None and mm < ours:
                    n1 += mm
                    wins += 1
                    wins_all[s] += 1
                else:
                    n1 += ours
        print('| %s | %d | %d | %+.1f%% | %d |' % (s, n0, n1, 100 * (n1 / n0 - 1), wins))
    print('\n样例：MiniMind 对未登录英文词 / 代码标识符的切分\n')
    for w in ['resighted', 'tarinfo', 'IPv4Network', 'srcStride', 'counterintuitively', 'hyperparameter', 'self.traverse', 'woocommerce', 'transformer', 'Tokenizers']:
        e = tok.encode(w)
        print('- `%s` → %d token：%s%s' % (w, len(e.ids), ' | '.join(repr(t) for t in e.tokens),
                                          '（含 unk）' if unk_id in e.ids else ''))


if __name__ == '__main__':
    main()
