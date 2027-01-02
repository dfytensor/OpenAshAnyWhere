# -*- coding: utf-8 -*-
"""s15_make_bpb_head.py — 构建 ghead 头部词表的 recipe（只写 data/bpb/heads/<profile>_<recipe>.json，不改产物文件）。

头部给两种用法：scripts/s13_exp_tokenizer.py 的 ghead:<recipe>[:rp<数>]（实验编码器），或 scripts/s16_make_ghead_artifact.py（打成产物）。
各 recipe 在 BPB 对照里的结果见 docs/04_results.md §10A。

recipe：
  poolcyr<K>       池 BPE 65,536（在 data/bpb/train_docs.jsonl 上训练，缓存 head_cache/bpe65536_pool_*）的非西里尔片按池频次取头部主体，
                   保留产物 head 的全部单字，末尾补 K 个西里尔片。--cyr-source ml（默认）= bpe65536_ml 的西里尔词条按 ru 统计语料频次；
                   --cyr-source bpe16k = s15a_ru_cyr_pieces.py 在 ru 统计语料上训练的 BPE 16k 的词条。
                   K=4000 / 12000 分别记为 poolcyr4000 / poolcyr12k（u16_ml_dp 用的是 poolcyr12k）。
  mlcyr<K>         不碰 LM 训练池的版本：同语料 BPE（artifacts/bpe65536_ml，s07 在统计语料上训练）的词条按 merge 顺序排头部主体，
                   再补 K 个西里尔片（--cyr-source bpe16k）。文件名 mlcyr<K/1000>k。
  poolwords        池片 + 产物头部/尾部词典里的 2–4 字中文词（按训练池分词单元词频）合并按频次排序（--words N），再补 --cyr 个西里尔片。
                   （中文词大多与 BPE 片重合，token 数几乎不变，见 §10A。）
  phr<N>ru<M>      在 poolcyr4000 的基础上，从产物原头部里挑非 cyr 词条：
                       - N 个按 BPB 训练池 8M 字符样本上的实际 DP 使用价值（usage*(base_tokens-1)）排序；
                       - M 个含西里尔词条按 ru 统计语料 1.5M 字符样本上的 DP 使用价值排序。
                    加 --stats-extra S 时再叠加从 13 组 stats 语料（与 eval 零重叠）挖掘的跨边界 DP 相邻对合并候选
                    （缓存 head_cache/stats_mined_pairs.json），如 phr8kru300 + 4000 记为 phr8kru300sm4k。
                    （这两类在 BPB 对照里都不如 poolcyr + rp2.0。）

用法（在 openashvoc2 目录）：
  .venv\\Scripts\\python.exe -X utf8 scripts\\s15_make_bpb_head.py --profile u16_ml --recipe poolcyr --cyr 12000 --cyr-source bpe16k
  .venv\\Scripts\\python.exe -X utf8 scripts\\s15_make_bpb_head.py --profile u16_ml --recipe mlcyr --cyr 12000 --cyr-source bpe16k
  .venv\\Scripts\\python.exe -X utf8 scripts\\s15_make_bpb_head.py --profile u16_ml --recipe phr8kru300 --extra-train 8000 --extra-ru 300
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
BPB = os.path.join(C.DATA, 'bpb')
CACHE = os.path.join(BPB, 'head_cache')
HEADS = os.path.join(BPB, 'heads')
PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
BS = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
BS_ORIG = list(BS)


def _u2b():
    bs = BS_ORIG[:]
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(u): bytes([b]) for b, u in zip(bs, cs)}


def has_cyr(s):
    return any(0x0400 <= ord(c) <= 0x052F for c in s)


def _cjk_char(c):
    o = ord(c)
    return 0x3400 <= o <= 0x9FFF or 0x20000 <= o <= 0x323AF or 0xF900 <= o <= 0xFAFF


def is_cjk(s):
    return bool(s) and all(_cjk_char(c) for c in s)


def decode_valid_tokens(tok_path, freq_path=None):
    """ByteLevel tokenizer 词表 -> [(id, decoded_text, count)]，只留合法 UTF-8 词条。"""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    vocab = tok.get_vocab()
    inv = {i: t for t, i in vocab.items()}
    u2b = _u2b()
    cm = {}
    if freq_path and os.path.exists(freq_path):
        for t in json.load(open(freq_path, encoding='utf-8'))['tokens']:
            cm[t['text']] = t['count']
    out = []
    for i in range(len(vocab)):
        tb = b''.join(u2b.get(ch, b'?') for ch in inv[i])
        try:
            s = tb.decode('utf-8')
        except UnicodeDecodeError:
            continue
        out.append((i, s, cm.get(s, 0)))
    return out


def get_pool_bpe():
    """在 train_docs.jsonl 上训练 ByteLevel BPE 65,536 并统计 token 频次（缓存到 head_cache）。"""
    os.makedirs(CACHE, exist_ok=True)
    tok_path = os.path.join(CACHE, 'bpe65536_pool_tokenizer.json')
    freq_path = os.path.join(CACHE, 'bpe_pool_train_freq.json')
    if not (os.path.exists(tok_path) and os.path.exists(freq_path)):
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, Regex
        docs = [d['text'] for d in C.iter_jsonl(os.path.join(BPB, 'train_docs.jsonl'))]
        print('训练 BPB 池 BPE：%d 篇 / %d 字符' % (len(docs), sum(map(len, docs))), flush=True)
        t0 = time.time()
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PAT), behavior='isolated'),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(docs, trainers.BpeTrainer(vocab_size=65536, special_tokens=[], show_progress=False,
                                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        tok.save(tok_path)
        print('  BPE 训练 %.0fs' % (time.time() - t0), flush=True)
        encs = tok.encode_batch(docs)
        cnt = Counter()
        for e in encs:
            cnt.update(e.ids)
        vocab = tok.get_vocab()
        inv = {i: t for t, i in vocab.items()}
        u2b = _u2b()
        rows = []
        for i, c in cnt.items():
            tb = b''.join(u2b.get(ch, b'?') for ch in inv[i])
            try:
                s = tb.decode('utf-8')
            except UnicodeDecodeError:
                continue
            rows.append({'text': s, 'count': c})
        rows.sort(key=lambda r: -r['count'])
        json.dump({'tokens': rows}, open(freq_path, 'w', encoding='utf-8'), ensure_ascii=False)
        print('  频次写入 %s（%d 条）' % (freq_path, len(rows)), flush=True)
    return decode_valid_tokens(tok_path, freq_path)


def get_ru_cyr_freq():
    """bpe65536_ml 的西里尔词条在 ru 统计语料上的频次（缓存）。"""
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, 'ru_cyr_freq.json')
    if os.path.exists(p):
        return [t['text'] for t in json.load(open(p, encoding='utf-8'))['tokens']]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(C.ARTIFACTS, 'bpe65536_ml', 'tokenizer.json'))
    vocab = tok.get_vocab()
    inv = {i: t for t, i in vocab.items()}
    u2b = _u2b()
    dec_cache = {}

    def dec(i):
        if i not in dec_cache:
            tb = b''.join(u2b.get(ch, b'?') for ch in inv[i])
            try:
                dec_cache[i] = tb.decode('utf-8')
            except UnicodeDecodeError:
                dec_cache[i] = None
        return dec_cache[i]

    cnt = Counter()
    for sh in C.stat_shards('ru'):
        for d in C.iter_jsonl(sh):
            for i in tok.encode(d['text']).ids:
                if has_cyr(dec(i)):
                    cnt[i] += 1
    rows = []
    for i, c in cnt.items():
        s = dec(i)
        if s:
            rows.append({'text': s, 'count': c})
    rows.sort(key=lambda r: -r['count'])
    json.dump({'tokens': rows}, open(p, 'w', encoding='utf-8'), ensure_ascii=False)
    return [t['text'] for t in rows]


def get_ru_cyr_bpe(v=16000):
    """s15a_ru_cyr_pieces.py 在 ru 统计语料上训练的 ByteLevel BPE(v) 的西里尔词条，按语料频次排序（缓存）。"""
    p = os.path.join(CACHE, 'ru_cyr_freq_bpe%dk.json' % (v // 1000))
    if not os.path.exists(p):
        raise SystemExit('missing %s: run scripts/s15a_ru_cyr_pieces.py %d first' % (p, v))
    return [t['text'] for t in json.load(open(p, encoding='utf-8'))['tokens']]


def base_components(profile, k=4000):
    """返回构建 poolcyr<k> 所需的组件。"""
    voc = OpenASHVoc2(os.path.join(C.ARTIFACTS, profile))
    H = voc.H
    pool = get_pool_bpe()
    pool.sort(key=lambda x: (-x[2], x[0]))
    pool_nocy = [(i, s, c) for i, s, c in pool if not has_cyr(s)]
    ru_cyr = get_ru_cyr_freq()
    reserved = [s for s in voc.head if len(s) == 1]
    return dict(voc=voc, H=H, pool=pool, pool_nocy=pool_nocy, ru_cyr=ru_cyr, reserved=reserved)


def build_head(comp, extras, k=4000):
    """reserved（原头部单字）与 extras 必留；其余从池高频片补满 H-k；末尾补 ru_cyr 前 k 个。"""
    H = comp['H']
    pool = comp['pool']
    pool_nocy = comp['pool_nocy']
    budget = H - k
    sel = set(comp['reserved'])
    sel.update(extras)
    for i, s, c in pool_nocy:
        if len(sel) >= budget:
            break
        if s and s not in sel:
            sel.add(s)
    assert len(sel) == budget, '头部预算不够：%d/%d' % (len(sel), budget)
    pool_sorted = [s for i, s, c in pool_nocy if s in sel]
    used = set(pool_sorted)
    extra_ordered = [s for s in extras if s not in used]
    used.update(extra_ordered)
    reserved_extra = [s for s in comp['reserved'] if s not in used]
    used.update(reserved_extra)
    rest = [s for s in sel if s not in used]
    out = pool_sorted + extra_ordered + reserved_extra + rest
    assert len(out) == budget, (len(out), len(pool_sorted), len(extra_ordered), len(reserved_extra), len(rest))
    seen = set(out)
    for s in comp['ru_cyr']:
        if len(out) >= H:
            break
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    for i, s, c in pool:
        if len(out) >= H:
            break
        if s not in seen:
            seen.add(s)
            out.append(s)
    assert len(out) == H, len(out)
    assert len(set(out)) == H, 'head 有重复'
    names = set(comp['voc']._names)
    assert not (set(out) & names), '与数位名字冲突'
    assert all(s in seen for s in comp['reserved'])
    return out


def dp_usage(text, pieces, Hv, maxlen=20, char_cost=2.5, rank_pen=0.5):
    """在 text 上做全局 DP，返回 Counter（词条字符串 -> 使用次数；单字兜底记为 None）。"""
    n = len(text)
    INF = 1e9
    best = [INF] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    get = pieces.get
    for i in range(n):
        bi = best[i]
        if bi >= INF:
            continue
        top = min(n, i + maxlen)
        for j in range(i + 1, top + 1):
            k = get(text[i:j])
            if k is not None:
                c = bi + 1.0 + rank_pen * k / Hv
                if c < best[j]:
                    best[j] = c
                    back[j] = i
        c = bi + char_cost
        if c < best[i + 1]:
            best[i + 1] = c
            back[i + 1] = i
    cnt = Counter()
    j = n
    while j > 0:
        i = back[j]
        if i + 1 == j and text[i] not in pieces:
            cnt[None] += 1
        else:
            cnt[text[i:j]] += 1
        j = i
    return cnt


def dp_count(s, pieces, Hv, maxlen=20, char_cost=2.5, rank_pen=0.5):
    n = len(s)
    best = [1e9] * (n + 1)
    best[0] = 0.0
    get = pieces.get
    for i in range(n):
        bi = best[i]
        if bi >= 1e9:
            continue
        for j in range(i + 1, min(n, i + maxlen) + 1):
            k = get(s[i:j])
            if k is not None:
                c = bi + 1.0 + rank_pen * k / Hv
                if c < best[j]:
                    best[j] = c
        c = bi + char_cost
        if c < best[i + 1]:
            best[i + 1] = c
    # 这里只用于估算额外词条顶掉的 base token 数；直接按 best[n] 的 token 数上限 floor
    # 由于需要整数 token 数，用简化：等于 head 内最长匹配 DP 的 token 数（cost 排序与 full 相同）
    return int(round(best[n]))


def _dp_tokens(s, pieces, Hv, maxlen=20):
    """词条串 s 在 head 下的最少 token 数（无兜底字符；纯词条 DP）。"""
    n = len(s)
    best = [10 ** 9] * (n + 1)
    best[0] = 0
    get = pieces.get
    for i in range(n):
        bi = best[i]
        if bi >= 10 ** 9:
            continue
        for j in range(i + 1, min(n, i + maxlen) + 1):
            if get(s[i:j]) is not None and bi + 1 < best[j]:
                best[j] = bi + 1
    return best[n]


def _rank_extras(comp, cands, docs, cache_path):
    """用 DP 使用价值对候选项排序（值 = 使用次数 * (base token 数 - 1)）。"""
    if os.path.exists(cache_path):
        obj = json.load(open(cache_path, encoding='utf-8'))
        print('使用缓存 %s（%d 条）' % (cache_path, len(obj['extras'])), flush=True)
        return obj['extras']
    base = build_head(comp, [], k=4000)
    S = comp['voc'].S
    bp = {s: S + i for i, s in enumerate(base) if 1 <= len(s) <= 20}
    sup = dict(bp)
    for k, s in enumerate(cands):
        if s not in sup:
            sup[s] = S + len(base) + k
    text = '\n'.join(docs)
    print('DP 使用排名：样本 %d 字符，候选 %d 条' % (len(text), len(cands)), flush=True)
    t0 = time.time()
    sc = dp_usage(text, sup, len(base) + len(cands))
    print('  DP 完成 %.0fs，用到 %d 个额外词条' % (time.time() - t0, sum(1 for s in cands if sc.get(s))), flush=True)
    rows = []
    for s in cands:
        c = sc.get(s, 0)
        if c <= 0:
            continue
        b = _dp_tokens(s, bp, len(base))
        rows.append((c * max(0, b - 1), c, b, s))
    rows.sort(key=lambda r: (-r[0], -r[1], r[3]))
    obj = {'rows': rows, 'extras': [r[3] for r in rows]}
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    json.dump(obj, open(cache_path, 'w', encoding='utf-8'), ensure_ascii=False)
    print('  保存 %s（%d 条可用）' % (cache_path, len(rows)), flush=True)
    return obj['extras']


def get_train_extras(comp, profile):
    p = os.path.join(CACHE, 'extras_train_rank.json')
    if os.path.exists(p):
        obj = json.load(open(p, encoding='utf-8'))
        print('使用缓存 %s（%d 条）' % (p, len(obj['extras'])), flush=True)
        return obj['extras']
    base = set(build_head(comp, [], k=4000))
    orig = json.load(open(os.path.join(C.ARTIFACTS, profile, 'head.json'), encoding='utf-8'))
    cands = []
    seen = set()
    for s in orig:
        if s in base or s in seen or not (2 <= len(s) <= 20) or has_cyr(s):
            continue
        seen.add(s)
        cands.append(s)
    docs = []
    n = 0
    for d in C.iter_jsonl(os.path.join(BPB, 'train_docs.jsonl')):
        docs.append(d['text'])
        n += len(d['text'])
        if n >= 8_000_000:
            break
    return _rank_extras(comp, cands, docs, p)


def get_ru_extras(comp, profile):
    p = os.path.join(CACHE, 'extras_ru_rank.json')
    if os.path.exists(p):
        obj = json.load(open(p, encoding='utf-8'))
        print('使用缓存 %s（%d 条）' % (p, len(obj['extras'])), flush=True)
        return obj['extras']
    base = set(build_head(comp, [], k=4000))
    orig = json.load(open(os.path.join(C.ARTIFACTS, profile, 'head.json'), encoding='utf-8'))
    cands = []
    seen = set()
    for s in orig:
        if s in base or s in seen or not (2 <= len(s) <= 20) or not has_cyr(s):
            continue
        seen.add(s)
        cands.append(s)
    docs = []
    n = 0
    for sh in C.stat_shards('ru'):
        for d in C.iter_jsonl(sh):
            docs.append(d['text'])
            n += len(d['text'])
            if n >= 1_500_000:
                break
        if n >= 1_500_000:
            break
    return _rank_extras(comp, cands, docs, p)


STATS_SAMPLE_CHARS = 1_500_000
W13 = {'bpbset': 0.2607, 'zh_ufw': 0.0958, 'mm_tail': 0.0954, 'zh_wiki': 0.0905,
       'zh_mm': 0.0873, 'code_repo': 0.0684, 'zh_sft': 0.0597, 'ru': 0.0577,
       'en_ufw': 0.0428, 'code_stack': 0.0383, 'en_mm': 0.0367, 'en_gut': 0.0335,
       'xlang': 0.0335}
REF_BPB = {'bpbset': 1.80413, 'zh_ufw': 1.76120, 'mm_tail': 0.93222, 'zh_wiki': 1.16168,
           'zh_mm': 1.23596, 'code_repo': 2.83333, 'zh_sft': 1.31739, 'ru': 2.31588,
           'en_ufw': 1.47696, 'code_stack': 1.24779, 'en_mm': 1.45213, 'en_gut': 1.88633,
           'xlang': 2.03554}
STATS_GROUPS = ['zh_ufw', 'zh_wiki', 'zh_mm', 'zh_sft', 'mm_tail', 'code_stack', 'code_repo',
                'en_ufw', 'en_mm', 'en_gut', 'ru', 'xlang']


def _dp_segment(text, pieces, Hv, maxlen=20, char_cost=2.5, rank_pen=0.5):
    """全局 DP 分词，返回 token 字符串列表（单字兜底保留原字符）。"""
    n = len(text)
    best = [1e9] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    get = pieces.get
    pen = rank_pen / Hv
    for i in range(n):
        bi = best[i]
        if bi >= 1e9:
            continue
        top = min(n, i + maxlen)
        for j in range(i + 1, top + 1):
            k = get(text[i:j])
            if k is not None:
                c = bi + 1.0 + pen * k
                if c < best[j]:
                    best[j] = c
                    back[j] = i
        c = bi + char_cost
        if c < best[i + 1]:
            best[i + 1] = c
            back[i + 1] = i
    out = []
    j = n
    while j > 0:
        i = back[j]
        out.append(text[i:j])
        j = i
    out.reverse()
    return out


def _load_stats_text(g, limit):
    parts = []
    n = 0
    if g == 'trainpool':
        it = (d['text'] for d in C.iter_jsonl(os.path.join(BPB, 'train_docs.jsonl')))
        for t in it:
            parts.append(t)
            n += len(t)
            if n >= limit:
                break
        return '\n'.join(parts)
    for sh in C.stat_shards(g):
        for d in C.iter_jsonl(sh):
            parts.append(d['text'])
            n += len(d['text'])
            if n >= limit:
                break
        if n >= limit:
            break
    return '\n'.join(parts)


def get_stats_mined(comp, profile):
    """在 13 领域 stats 语料（与 eval 零重叠）上挖掘跨边界相邻 token 合并候选。

    基头部是 phr8kru300；每条候选在一组 stats 样本中的价值 = 出现次数 * w_g*bpb_g/T_g，
    其中 w_g 为 13 组 eval 字节权重（trainpool 代替 bpbset），bpb_g 为 ref BPE 终值，
    T_g 为该组样本在当前 head 下的 token 数；count<2 的噪声略过。缓存到 head_cache。
    """
    p = os.path.join(CACHE, 'stats_mined_pairs.json')
    if os.path.exists(p):
        obj = json.load(open(p, encoding='utf-8'))
        print('使用缓存 %s（%d 条）' % (p, len(obj['ranked'])), flush=True)
        return [r[0] for r in obj['ranked']]
    tr = get_train_extras(comp, profile)
    ru = get_ru_extras(comp, profile)
    base = build_head(comp, tr[:8000] + ru[:300], k=4000)
    hs = set(base)
    names = set(comp['voc']._names)
    S = comp['voc'].S
    pieces = {s: S + i for i, s in enumerate(base) if 1 <= len(s) <= 20}
    score = {}
    total_cnt = Counter()
    tinfo = {}
    for g in STATS_GROUPS + ['trainpool']:
        text = _load_stats_text(g, STATS_SAMPLE_CHARS)
        seg = _dp_segment(text, pieces, len(base))
        T_g = len(seg)
        w = W13['bpbset'] if g == 'trainpool' else W13[g]
        bpb = REF_BPB['bpbset'] if g == 'trainpool' else REF_BPB[g]
        coef = w * bpb / T_g
        cnt = Counter()
        for a, b in zip(seg, seg[1:]):
            if len(a) + len(b) <= 20:
                s = a + b
                if s not in hs and s not in names:
                    cnt[s] += 1
        kept = 0
        for s, c in cnt.items():
            if c >= 2:
                score[s] = score.get(s, 0.0) + c * coef
                total_cnt[s] += c
                kept += 1
        tinfo[g] = {'chars': len(text), 'tokens': T_g, 'pairs': len(cnt), 'kept': kept}
        print('  stats %-10s tokens %8d kept %6d' % (g, T_g, kept), flush=True)
    ranked = [(s, sc, total_cnt[s]) for s, sc in sorted(
        score.items(), key=lambda kv: (-kv[1], -total_cnt[kv[0]], kv[0]))]
    obj = {'ranked': ranked, 'tinfo': tinfo}
    os.makedirs(CACHE, exist_ok=True)
    json.dump(obj, open(p, 'w', encoding='utf-8'), ensure_ascii=False)
    print('  保存 %s（%d 条）' % (p, len(ranked)), flush=True)
    return [r[0] for r in ranked]


def get_ml_bpe(name='bpe65536_ml'):
    """同语料 BPE（s07 在统计语料上训练的 artifacts/<name>）的词表，按 merge 顺序（= 它自己训练语料里的频次顺序）：
    [(顺序号, 词条)]，只留合法 UTF-8、1–20 字符的词条。给 mlcyr 配方用：头部片不依赖 LM 训练池，只依赖统计语料。"""
    rows = decode_valid_tokens(os.path.join(C.ARTIFACTS, name, 'tokenizer.json'))
    out, seen = [], set()
    for i, s, c in rows:
        if s and len(s) <= 20 and s not in seen:
            seen.add(s)
            out.append((i, s))
    return out


def get_pool_words(voc, cache_name='pool_word_counts.json', scan=400_000):
    """2–4 字纯中文词（产物原头部里的 + 尾部词典按节省量从大到小的前 scan 条里的），在 BPB 训练池
    （data/bpb/train_docs.jsonl）上按分词单元计的出现次数（缓存）。返回 [{'text','count'}] 按次数降序。"""
    p = os.path.join(CACHE, cache_name)
    if os.path.exists(p):
        return json.load(open(p, encoding='utf-8'))['words']
    cands = set()
    for s in voc._pieces[voc.S:]:
        if 2 <= len(s) <= 4 and is_cjk(s):
            cands.add(s)
    for i in range(min(scan, voc.N)):
        s = voc.piece(i)
        if 2 <= len(s) <= 4 and is_cjk(s):
            cands.add(s)
    cnt = Counter()
    for d in C.iter_jsonl(os.path.join(C.DATA, 'bpb', 'train_docs.jsonl')):
        for u in voc.seg.cut(d['text']):
            if u in cands:
                cnt[u] += 1
    rows = [{'text': u, 'count': c} for u, c in cnt.items() if c > 0]
    rows.sort(key=lambda r: (-r['count'], r['text']))
    os.makedirs(CACHE, exist_ok=True)
    json.dump({'words': rows, 'note': '2-4 char CJK words from the artifact head and tail dictionary, counted as segmenter units on the BPB train pool'},
              open(p, 'w', encoding='utf-8'), ensure_ascii=False)
    return rows


def build_freq_head(comp, words, k=4000):
    """按频次排的头部：保留单字放最前；池片（BPE 在池上的词频）与 words（分词单元词频）合在一起按次数降序补满 H-k；
    末尾补 ru_cyr 前 k 个。给带排序惩罚的全局 DP（ghead:...:rp2.0）用：越常用的片越便宜。"""
    H = comp['H']
    budget = H - k
    reserved = comp['reserved']
    rset = set(reserved)
    poolcnt = {s: c for i, s, c in comp['pool_nocy']}
    items = [(c, s) for i, s, c in comp['pool_nocy'] if s and s not in rset]
    items += [(int(c), w) for w, c in words if w not in rset]
    items += [(int(poolcnt.get(s, 0)), s) for s in reserved]        # 保留单字也按池频次排：常用字靠前，池里没有的字（其它文字）排到最后
    items.sort(key=lambda x: (-x[0], x[1]))
    out, seen = [], set()
    need = len(rset)                                                # 还没出现的保留单字数：给它们留位置
    for c, s in items:
        if len(out) >= budget:
            break
        if s in seen:
            continue
        if s not in rset and len(out) + need >= budget:
            continue
        seen.add(s)
        out.append(s)
        if s in rset:
            need -= 1
    assert need == 0 and len(out) == budget, '头部预算不够：%d/%d' % (len(out), budget)
    for s in comp['ru_cyr']:
        if len(out) >= H:
            break
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    for i, s, c in comp['pool']:
        if len(out) >= H:
            break
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    assert len(out) == H, len(out)
    assert len(set(out)) == H, 'head 有重复'
    assert not (set(out) & set(comp['voc']._names)), '与数位名字冲突'
    assert all(s in seen for s in reserved)
    return out


def write_head(profile, recipe, head, info):
    os.makedirs(HEADS, exist_ok=True)
    info = dict(info)
    info.update({'recipe': recipe, 'profile': profile, 'H': len(head)})
    path = os.path.join(HEADS, '%s_%s.json' % (profile, recipe))
    json.dump({'info': info, 'head': head}, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
    print('wrote %s | %d entries | %d bytes' % (path, len(head), os.path.getsize(path)))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='u16_ml')
    ap.add_argument('--recipe', default='poolcyr4000')
    ap.add_argument('--cyr', type=int, default=4000)
    ap.add_argument('--extra-train', type=int, default=8000)
    ap.add_argument('--extra-ru', type=int, default=300)
    ap.add_argument('--stats-extra', type=int, default=0)
    ap.add_argument('--cyr-source', default='ml', help='ml = bpe65536_ml 的西里尔词条按 ru 统计语料频次（默认）；bpe16k = 在 ru 统计语料上训练的 ByteLevel BPE 16k 的词条（s15a）')
    ap.add_argument('--words', type=int, default=0, help='poolwords 配方：从产物尾部词典换入的 2–4 字中文词条数（按训练池分词单元词频）')
    a = ap.parse_args()
    comp = base_components(a.profile, a.cyr)
    cyr_source = 'bpe65536_ml cyr tokens ranked by ru stats frequency'
    if a.cyr_source == 'bpe16k':
        comp['ru_cyr'] = get_ru_cyr_bpe(16000)
        cyr_source = 'ByteLevel BPE 16k trained on ru stats corpus (s15a_ru_cyr_pieces.py), cyr tokens ranked by corpus frequency'
    elif a.cyr_source != 'ml':
        raise SystemExit('unknown cyr-source %s' % a.cyr_source)
    if a.recipe.startswith('poolcyr'):
        head = build_head(comp, [], k=a.cyr)
        info = {'K_cyr': a.cyr, 'budget_pool': len(head) - a.cyr,
                'reserved_singles': len(comp['reserved']),
                'pool_source': 'BPE 65536 trained on data/bpb/train_docs.jsonl',
                'cyr_source': cyr_source}
        write_head(a.profile, a.recipe, head, info)
    elif a.recipe == 'mlcyr':
        # 同语料 BPE（统计语料上训练）的词条按 merge 顺序排头部 + K 个西里尔片；不碰 LM 训练池
        rows = get_ml_bpe()
        noncyr = [(k, s, len(rows) - k) for k, s in enumerate(s for _, s in rows if not has_cyr(s))]
        comp2 = dict(comp, pool_nocy=noncyr, pool=[(k, s, len(rows) - k) for k, s in enumerate(s for _, s in rows)])
        head = build_freq_head(comp2, [], k=a.cyr)
        info = {'K_cyr': a.cyr, 'budget_pool': len(head) - a.cyr,
                'reserved_singles': len(comp['reserved']),
                'order': 'same-corpus BPE (artifacts/bpe65536_ml, trained on the stats corpus) tokens in merge order, reserved singles by that order, then cyr',
                'pool_source': 'artifacts/bpe65536_ml/tokenizer.json (s07, stats corpus) — independent of the LM train pool',
                'cyr_source': cyr_source}
        write_head(a.profile, 'mlcyr%dk' % (a.cyr // 1000), head, info)
    elif a.recipe == 'poolwords':
        poolset = {s for i, s, c in comp['pool']}
        words = [(r['text'], r['count']) for r in get_pool_words(comp['voc']) if r['text'] not in poolset][:a.words]
        head = build_freq_head(comp, words, k=a.cyr)
        info = {'K_cyr': a.cyr, 'N_words': len(words), 'budget_pool': len(head) - a.cyr,
                'reserved_singles': len(comp['reserved']),
                'order': 'pool BPE pieces, words and reserved singles together by train-pool frequency (reserved chars absent from the pool last), then cyr',
                'pool_source': 'BPE 65536 trained on data/bpb/train_docs.jsonl (token counts on the pool)',
                'words_source': 'artifact tail dictionary 2-4 char CJK words counted as segmenter units on the BPB train pool (head_cache/pool_word_counts.json)',
                'cyr_source': cyr_source}
        write_head(a.profile, 'poolwords%dcyr%d' % (a.words, a.cyr), head, info)
    elif a.recipe.startswith('phr'):
        train_rank = get_train_extras(comp, a.profile)
        ru_rank = get_ru_extras(comp, a.profile)
        extras = train_rank[:a.extra_train] + ru_rank[:a.extra_ru]
        info = {'K_cyr': a.cyr, 'N_train_extras': a.extra_train, 'N_ru_extras': a.extra_ru,
                'reserved_singles': len(comp['reserved']),
                'pool_source': 'BPE 65536 trained on data/bpb/train_docs.jsonl',
                'cyr_source': cyr_source,
                'extras_source': 'original artifact head pieces (len 2..20, non-cyr) ranked by DP usage value on 8M chars of BPB train pool',
                'ru_extras_source': 'original artifact head cyr pieces ranked by DP usage value on 1.5M chars of ru stats corpus'}
        if a.stats_extra:
            stats_rank = get_stats_mined(comp, a.profile)
            extras = extras + stats_rank[:a.stats_extra]
            info['N_stats_extras'] = a.stats_extra
            info['stats_extras_source'] = (
                'cross-boundary phrases mined from 13 stats corpora (1.5M chars each + train pool 1.5M) '
                'by DP adjacent-pair weighted value using 13-group BPB bytes weights')
        head = build_head(comp, extras, k=a.cyr)
        write_head(a.profile, a.recipe, head, info)
    else:
        raise SystemExit('unknown recipe: %s' % a.recipe)


if __name__ == '__main__':
    main()
