# -*- coding: utf-8 -*-
"""vocab_build.py — 词表重新收集 + 数位分配优化 + 产物落盘。

目标：真实 token id 预算 vmax 固定时，最小化语料期望 token 数（= 最大化字节/token）。
决策变量：
    H  头部（1 码）条数   —— 谁配得上 1 个 id
    a  2 码数位大小       —— (ts_i, te_j) 寻址 a² 条
    b  3 码数位大小       —— (rs_i, rc_j, re_k) 寻址 b³ 条
约束：S + H + 2a + 3b ≤ vmax 且 a² + b³ ≥ |tail|。

单元（编码单元）的非头部代价：
    ecost(u) = 尾部代价（按尾部名次：前 a² 条 2 码，其余 3 码）
               单字符即此代价；多字符取 min(尾部代价, 字符数)
    节省(u) = f(u) · (ecost(u) − 1)
头部 = 节省最大的 H 个（ASCII 可见字符强制进头部）。尾部名次依赖头部 → 不动点迭代（2-3 轮收敛）。
尾部排序：实测确认单元（按加权频次）→ 旧词典未命中条目（保持旧序）→ 未确认新单元 → 其余码点。

短语回并的激活规则（与 Segmenter / 编码器一致）：
    · 进头部的短语一定回并（1 码）
    · 没进头部但 ≥3 个 token、且落在尾部 2 码区的短语也回并（2 码 < 3 码）
    · 其余短语不回并（编码时就是它们各自的 token）
"""
import json
import math
import os
import time

import numpy as np

from .tokenizer import h64

FORCED_ASCII = [chr(c) for c in range(32, 127)] + ['\n', '\t', '\r']
H_MIN = 1500

# 初代 open_ash_voc.py 的 special tokens，顺序与 id 完全沿用（<|pad|>=0 ... <|unk|>=10 ... </tool_response>=34）
LEGACY_SPECIALS = ["<|pad|>", "<|im_start|>", "<|im_end|>", "<|think|>",
                   "<|end_think|>", "<|user|>", "<|agent|>", "<|system|>",
                   "<|func|>", "<|args|>", "<|unk|>",
                   "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
                   "<|quad_start|>", "<|quad_end|>",
                   "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
                   "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>",
                   "<tts_text_eod>", "<tts_text_bos_single>", "<|tools|>", "<|end_tools|>",
                   "<tool_call>", "</tool_call>",
                   "<tool_response>", "</tool_response>"]


def icbrt(n):
    """最小整数 b 使 b³ ≥ n。"""
    b = int(math.ceil(n ** (1.0 / 3.0))) if n > 0 else 1
    while b > 1 and (b - 1) ** 3 >= n:
        b -= 1
    while b ** 3 < n:
        b += 1
    return b


def codepoints():
    return [chr(cp) for cp in range(0x110000) if not (0xD800 <= cp <= 0xDFFF)]


def legacy_vocab():
    from . import corpus as C
    return json.load(open(C.LEGACY_VOCAB, encoding='utf-8'))['voc']


def legacy_specials(verify=True):
    """初代 OpenASHVoc 的 special tokens（id 0..S-1）。verify=True 时与初代词表文件逐个核对。"""
    if verify:
        from . import corpus as C
        v = json.load(open(C.LEGACY_AGENT, encoding='utf-8'))
        itt = {int(k): t for k, t in v['id_to_token'].items()}
        got, i = [], 0
        while i in itt and itt[i].startswith('<'):
            got.append(itt[i])
            i += 1
        assert got == LEGACY_SPECIALS, 'special tokens 与初代词表不一致'
    return list(LEGACY_SPECIALS)


def build_vocab(counts, weights, chars, legacy, special, out_dir, vmax, merge_seqs=None,
                confirmed=3, hot_k=400_000, hmm=True, label='', verbose=True, a_step=128, head_rule='savings',
                subwords=None, force_subwords='none', force_scripts=None, attach_space=False, wide_letters=False):
    """counts: {source: {unit: count}}（当前激活 merge 集合下的实测单元频次）
    weights: {source: 权重}；chars: {source: 字符数}；legacy: 旧词表 list[str]；merge_seqs: {短语串: token 序列}
    attach_space: 统计时是否把前导空格贴到词上（写进 meta，编码器按它初始化 Segmenter）
    wide_letters: 统计时是否用宽模式成词（组合符号进词、假名 / 谚文成词；同样写进 meta）
    返回 dict：meta / head_units / tail_units / merges（激活的 token 序列）/ a / b。"""
    t0 = time.time()
    log = []

    def pr(*a):
        s = ' '.join(str(x) for x in a)
        log.append(s)
        if verbose:
            print(s, flush=True)

    merge_seqs = merge_seqs or {}
    W = sum(weights.values())
    f, raw = {}, {}
    for s, cnt in counts.items():
        w = weights.get(s, 0.0) / W
        if w <= 0 or not chars.get(s):
            continue
        k = w * 1e9 / chars[s]
        for u, c in cnt.items():
            f[u] = f.get(u, 0.0) + k * c
            raw[u] = raw.get(u, 0) + c
    sp_set = set(special)
    forced_units = list(FORCED_ASCII)      # 强制进头部的单元：ASCII 可见字符/空白 + 子词表
    # subwords: {'ascii': [...], 'cyr': [...]}（兼容旧的列表格式 = 只有 ascii）。
    # 子词默认不强制：它们和别的单元一样按"节省的 token 数"竞争头部（不强制时代价是 2 码，节省 = 频次，
    # 与边缘头部单元的边际价值相同，强制只会挤掉更高频的单元）。force_subwords='all'/'auto' 时才强制：
    # force_scripts 决定哪些文字的子词表允许强制（ASCII 总是；西里尔只在权重里有对应语料时）。
    sub_tables = dict(subwords) if isinstance(subwords, dict) else ({'ascii': list(subwords)} if subwords else {})
    force_set = set(force_scripts) if force_scripts is not None else {'ascii'}
    sub_list = list(dict.fromkeys(p for sc, ps in sub_tables.items() if sc in force_set for p in ps))   # 跨表去重（latin 表里也有纯 ASCII 子词）
    sub_set = set(sub_list)
    force_all = force_subwords == 'all' or (force_subwords == 'auto' and vmax >= 49152)
    if sub_list and force_all:
        for c in sub_list:
            if raw.get(c, 0) < confirmed:
                raw[c] = confirmed
                f.setdefault(c, 0.0)
    if not force_all:
        sub_set = set()                    # 不强制：子词只作为普通单元参与竞争
    for c in forced_units:                 # ASCII 可见字符/空白强制视为"已确认"（语料里没出现也占一个头部 id）
        if raw.get(c, 0) < confirmed:
            raw[c] = confirmed
            f.setdefault(c, 0.0)
    lrank = {w: i for i, w in enumerate(legacy)}
    conf = [u for u in f if raw[u] >= confirmed and u not in sp_set]
    conf.sort(key=lambda u: (-f[u], lrank.get(u, 1 << 40), u))
    conf_set = set(conf)
    tier2 = [w for w in legacy if w not in conf_set and w not in sp_set]
    tier2_set = set(tier2)
    tier3 = sorted((u for u in f if raw[u] < confirmed and u not in tier2_set and u not in sp_set),
                   key=lambda u: (-f[u], u))
    seen = conf_set | tier2_set | set(tier3)
    tier4 = [c for c in codepoints() if c not in seen]
    del seen
    full = conf + tier2 + tier3 + tier4
    N = len(full)
    n_conf, n_t2, n_t3, n_t4 = len(conf), len(tier2), len(tier3), len(tier4)
    n_new = sum(1 for u in conf if u not in lrank)
    pr('[%s] 单元: 实测确认 %d (旧词典没有的 %d) + 旧词典未命中 %d + 未确认新单元 %d + 码点 %d = %d  (%.0fs)' % (
        label, n_conf, n_new, n_t2, n_t3, n_t4, N, time.time() - t0))

    nchar_all = np.fromiter((len(u) for u in full), np.int32, N)
    freq_all = np.zeros(N, np.float64)
    freq_all[:n_conf] = [f[u] for u in conf]
    forced_pos = {}
    for i in range(n_conf):
        u = full[i]
        if (len(u) == 1 and u in FORCED_ASCII_SET) or u in sub_set:
            forced_pos[u] = i
    missing = [c for c in FORCED_ASCII if c not in forced_pos]
    assert not missing, 'ASCII 字符未出现在确认单元中: %r' % missing
    fw, nw = freq_all[:n_conf], nchar_all[:n_conf]
    fo_ascii = np.zeros(n_conf, bool)
    fo_ascii[[forced_pos[c] for c in FORCED_ASCII]] = True
    # 子词按加权频次降序；小词表装不下时只强制最有用的前几个（见 solve）
    piece_order = np.array(sorted((forced_pos[c] for c in sub_list if c in forced_pos), key=lambda i: -freq_all[i]),
                           dtype=np.int64)
    single = nw == 1
    eps = np.arange(n_conf, dtype=np.float64) * 1e-9
    S = len(special)

    def eff_cost(in_head, a2):
        cum = np.cumsum(in_head)
        rank = np.arange(n_conf) - cum + in_head
        tc = np.where(rank < a2, 2, 3)
        return np.where(single, tc, np.minimum(tc, nw))

    def solve(a, b, H):
        a2 = a * a
        # 强制单元不能挤占整个头部：至少留 H_free 给自由竞争的名额；超出的子词按频次从低到高放弃强制（仍可正常竞争）
        H_free = max(512, H // 3)
        K_allowed = max(0, H - int(fo_ascii.sum()) - H_free)
        fo = fo_ascii.copy()
        if len(piece_order) > K_allowed:          # 装不下的子词放弃强制（仍可正常竞争头部）
            fo[piece_order[K_allowed:]] = False
        if len(piece_order):
            fo[piece_order[:K_allowed]] = True
        in_head = fo.copy()
        eff = eff_cost(in_head, a2)
        for _ in range(10):
            sav = fw * (eff - 1) - eps if head_rule == 'savings' else fw - eps     # 'freq' = 初代式"按词频选头部"
            sav[fo] = np.inf
            n_forced = int(fo.sum())
            H_eff = min(H - n_forced, n_conf - n_forced)      # H 含强制进头部的 ASCII 字符
            cand = np.flatnonzero(~fo)
            new = fo.copy()
            if H_eff > 0 and len(cand):
                if len(cand) > H_eff:
                    sel = cand[np.argpartition(-sav[cand], H_eff - 1)[:H_eff]]
                else:
                    sel = cand
                new[sel] = True
            if np.array_equal(new, in_head):
                break
            in_head = new
            eff = eff_cost(in_head, a2)
        T = float(fw[in_head].sum() + (fw * eff * (~in_head)).sum())
        return T, in_head, eff, fo

    def eval_a(a):
        b = icbrt(N - a * a)
        H = vmax - S - 2 * a - 3 * b
        if H < H_MIN:
            return None
        for _ in range(6):
            T, in_head, eff, fo = solve(a, b, H)
            n_tail = N - int(in_head.sum())
            if b > 1 and a * a + (b - 1) ** 3 >= n_tail:
                b -= 1
                H += 3
                continue
            break
        return (T, a, b, H, in_head, eff, fo)

    curve = []
    best, a = None, 64
    while True:                                  # 粗扫
        r = eval_a(a)
        if r is None:
            break
        curve.append((a, r[0], r[2], r[3]))
        if best is None or r[0] < best[0]:
            best = r
        a += a_step
    assert best is not None, '词表预算太小'
    for step, span in ((max(1, a_step // 8), a_step), (1, max(1, a_step // 8))):   # 两级细扫
        center = best[1]
        for a in range(max(64, center - span), center + span + 1, step):
            r = eval_a(a)
            if r is not None and r[0] < best[0]:
                best = r
        curve.append((best[1], best[0], best[2], best[3]))
    T, a, b, H, in_head, eff, fo = best
    a2 = a * a
    pr('[%s] 选定 a=%d b=%d H=%d  (数位 id %d, 可寻址 %d)  估计 %.4f token/字符 = %.3f 字/token  (%.0fs)' % (
        label, a, b, H, 2 * a + 3 * b, a2 + b ** 3, T / 1e9, 1e9 / T, time.time() - t0))

    # ---------------- 头部：ASCII 在前，其后 单字符 → 多字符，各按节省降序 ----------------
    sav = fw * (eff - 1) if head_rule == 'savings' else fw
    rest = [int(i) for i in np.flatnonzero(in_head) if not fo[i]]
    rest.sort(key=lambda i: (0 if single[i] else 1, -sav[i], full[i]))
    head_order = [forced_pos[c] for c in FORCED_ASCII] + [int(i) for i in piece_order if fo[i]] + rest
    head_units = [full[i] for i in head_order]
    assert len(head_units) == int(in_head.sum()) and len(set(head_units)) == len(head_units)
    H = len(head_units)
    assert S + H + 2 * a + 3 * b <= vmax, '超过词表预算'
    head_set = set(head_units)
    keep = np.ones(N, bool)
    keep[head_order] = False
    tail_units = [u for u, k in zip(full, keep) if k]
    N_tail = len(tail_units)
    assert a2 + b ** 3 >= N_tail, '寻址空间不足'
    tail_f = freq_all[keep]
    tail_len = nchar_all[keep]
    via = np.zeros(N_tail, bool)
    for i in range(a2, N_tail):
        u = tail_units[i]
        if 2 <= len(u) <= 3 and (u[0] in head_set) and all(c in head_set for c in u):
            via[i] = True
    n_via = int(via.sum())
    t_head = float(fw[in_head].sum())
    t_code2 = float(tail_f[:a2].sum()) * 2
    t_code3 = float(tail_f[a2:][~via[a2:]].sum()) * 3
    t_via = float((tail_f[via] * tail_len[via]).sum())
    # 激活的 merge：
    #   · 头部短语 → 1 码
    #   · 尾部短语且落在 2 码区：≥3 token 的一律回并（2 码 < 3 个以上单 token）；
    #     2 token 的只要有一段不在头部就回并（' ' + 2 码词 = 3 token → ' 词' 2 码 = 2 token；BPE 的空格就是这样被吸收的）
    merges = []
    for u in head_units:
        if u in merge_seqs:
            merges.append(list(merge_seqs[u]))
    two_code = set(tail_units[:a2])
    n_tail_merge = 0
    for p, seq in merge_seqs.items():
        if p in head_set or p not in two_code:
            continue
        if len(seq) >= 3 or any(part not in head_set for part in seq):
            merges.append(list(seq))
            n_tail_merge += 1

    # ---------------- 落盘 ----------------
    os.makedirs(out_dir, exist_ok=True)
    K = min(hot_k, N_tail)
    V = S + H + 2 * a + 3 * b
    blob = ''.join(tail_units).encode('utf-8')
    cp_lens = np.fromiter((len(u) for u in tail_units), np.int64, N_tail)
    byte_lens = np.fromiter((len(u.encode('utf-8')) for u in tail_units), np.uint32, N_tail)   # 产物里存字节长度
    starts = np.cumsum(cp_lens) - cp_lens
    single_idx = np.flatnonzero(cp_lens == 1)
    cps = np.frombuffer(blob.decode('utf-8').encode('utf-32-le'), np.uint32)[starts[single_idx]]
    hs = np.fromiter((h64(u) for u in tail_units[K:]), np.uint64, N_tail - K)
    order = np.argsort(hs, kind='stable')
    hs = hs[order]
    hidx = np.arange(K, N_tail, dtype=np.uint64)[order]
    assert N_tail - K < 2 or not np.any(hs[1:] == hs[:-1]), '冷区哈希冲突'
    meta = {'format': 2, 'label': label, 'vmax': vmax, 'S': S, 'H': H, 'a': a, 'b': b, 'V': V,
            'digit_ids': 2 * a + 3 * b, 'addressable': H + a2 + b ** 3, 'tail': N_tail, 'hot_k': K, 'hmm': bool(hmm),
            'confirmed_min_count': confirmed, 'weights': weights,
            'n_units': {'confirmed': n_conf, 'new_in_confirmed': n_new, 'legacy_unconfirmed': n_t2,
                        'new_unconfirmed': n_t3, 'codepoints': n_t4, 'total': N},
            'n_merges': len(merges), 'n_head_merges': len(merges) - n_tail_merge, 'n_tail_merges': n_tail_merge,
            'head_rule': head_rule,
            'n_via': n_via, 'estimate_tokens_per_1e9_chars': T, 'estimate_chars_per_token': 1e9 / T,
            'n_subwords': {sc: len(ps) for sc, ps in sub_tables.items()}, 'n_forced': int(fo.sum()),
            'attach_space': int(bool(attach_space)), 'force_subwords': force_subwords, 'force_scripts': sorted(force_set),
            'wide_letters': int(bool(wide_letters)),
            'estimate_breakdown': {'head': t_head, 'code2': t_code2, 'code3': t_code3, 'via_chars': t_via},
            'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'seconds': round(time.time() - t0, 1), 'scan_curve': curve}
    json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump(special, open(os.path.join(out_dir, 'special.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump(head_units, open(os.path.join(out_dir, 'head.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    json.dump(merges, open(os.path.join(out_dir, 'merges.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    if sub_tables:
        json.dump({sc: list(ps) for sc, ps in sub_tables.items()},
                  open(os.path.join(out_dir, 'subwords.json'), 'w', encoding='utf-8'), ensure_ascii=False,
                  separators=(',', ':'))
    with open(os.path.join(out_dir, 'tail.bin'), 'wb') as fh:
        fh.write(blob)
    np.save(os.path.join(out_dir, 'tail_len.npy'), byte_lens)
    np.save(os.path.join(out_dir, 'via.npy'), np.packbits(via))
    np.save(os.path.join(out_dir, 'tail_single_cp.npy'), cps.astype(np.uint32))
    np.save(os.path.join(out_dir, 'tail_single_idx.npy'), single_idx.astype(np.uint32))
    np.save(os.path.join(out_dir, 'tail_hash.npy'), hs)
    np.save(os.path.join(out_dir, 'tail_hidx.npy'), hidx.astype(np.uint32))
    pr('[%s] 落盘 %s  V=%d  尾部 %d 条 (热区 %d)  merge %d (头部 %d + 尾部 %d)  via %d  (%.0fs)' % (
        label, out_dir, V, N_tail, K, len(merges), len(merges) - n_tail_merge, n_tail_merge, n_via, time.time() - t0))
    return {'meta': meta, 'head_units': head_units, 'tail_units': tail_units, 'merges': merges, 'a': a, 'b': b,
            'log': log}


FORCED_ASCII_SET = set(FORCED_ASCII)
