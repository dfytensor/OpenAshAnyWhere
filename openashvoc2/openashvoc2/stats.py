# -*- coding: utf-8 -*-
"""stats.py — 多进程统计语料（多进程 worker：raw 词频 / n-gram / 回并后的单元频次）。

Windows 用 spawn：worker 通过 initializer 拿到 Segmenter 的配置（merge 集合可 pickle），
每个 worker 自己从 JSONL shard 读文本，父进程不传文本。

短语合法性规则（n-gram 候选），token 类别：
    W   词（首字符为字母/数字）      SP  单个空格        WS  纯空白 token
    PF  句末标点（。！？；!?;…）      P   其它标点/符号    NL  含换行的 token
    r1（保守）：首尾必须是词（可带一个前导空格），中间只能是词或单个空格；纯空白串可以
    r2（均衡）：首尾可以是词或标点（可带一个前导空格），中间可以是词/标点/单个空格，但句末标点只能在末尾；
                纯空白串可以            →  ' /'、' ='、' = 1'、' //'、'word,'、'的。'
    r4（默认）：r2 + 允许以换行结尾（':\\n'、'。\\n'、'}\\n'）+ 纯空白串 n-gram 放宽到 8 个 token（'\\n    '、'\\n\\t\\t'）
    r3（最大）：除换行外任意 token 都可以进短语（首尾非空白，可带一个前导空格）；纯空白串可以
"""
import os
import unicodedata
from collections import Counter

import numpy as np

from . import corpus as C
from .segment import Segmenter, group_letters
from .subword import Subwords, SubwordSet, script_of

BARRIER = 65535
PF_CHARS = set('。！？；!?;…')
_SEG = None
_TID = None
_W = _WS = _SP = _IN = _FIRST = _LAST = _REQ2 = None
_WSC = None
_WS_TOKENS = None
_KNOWN = None
_SW = None
_WIDE = False


def wordlike(tok):
    """"词"：首字符为字母/数字（允许带一个前导空格：' the'）。"""
    return unicodedata.category(tok[1] if (tok[:1] == ' ' and len(tok) > 1) else tok[0])[0] in 'LN'


def _init(merges=(), hmm=True, tid=None, rule='r4', allow_punct=False, known=None, pieces=None, attach=False, wide=False):
    global _SEG, _TID, _W, _WS, _SP, _IN, _FIRST, _LAST, _REQ2, _KNOWN, _SW, _WSC, _WS_TOKENS, _WIDE
    cpus = os.environ.get('OPENASHVOC2_CPUS')       # 可选：把 worker 钉在一组逻辑处理器上（如 "16,17,18"），和别的任务互不干扰
    if cpus:
        try:
            import psutil
            psutil.Process().cpu_affinity([int(x) for x in cpus.split(',') if x.strip()])
        except Exception:
            pass
    if allow_punct:                     # 兼容旧参数
        rule = 'r3'
    _WIDE = bool(wide)
    _SEG = Segmenter(merges, hmm=hmm, attach=attach, wide=_WIDE)
    _KNOWN = known                      # 已确认的未登录词候选（上一轮频次 >= 阈值）；其余走子词兜底
    _SW = SubwordSet(pieces, wide=_WIDE) if pieces else None
    _WSC = None
    if tid is not None:
        _TID = {t: i for i, t in enumerate(tid)}
        n = len(tid) + 1
        W = np.array([wordlike(t) for t in tid] + [False])
        WS = np.array([t.isspace() for t in tid] + [False])
        SP = np.array([t == ' ' for t in tid] + [False])
        NL = np.array([('\n' in t or '\r' in t) for t in tid] + [False])
        PF = np.array([(len(t) == 1 and t in PF_CHARS) for t in tid] + [False])
        P = ~(W | WS) & ~PF
        VALID = np.ones(n, bool)
        VALID[-1] = False                  # 屏障行（词表外 token）不属于任何类别
        W &= VALID
        P &= VALID
        # 空白 token 编码（3 bit）：纯空白 n-gram 用紧凑键；非空白 = 7（屏障）
        wsc = np.full(n, 7, np.uint8)
        ws_tokens = []
        for i, t in enumerate(tid):
            if t.isspace() and len(ws_tokens) < 7:
                wsc[i] = len(ws_tokens)
                ws_tokens.append(t)
        _WSC = wsc
        _WS_TOKENS = ws_tokens
        if rule == 'r1':
            IN, FIRST, LAST, REQ2 = W | SP, W | SP, W, W
        elif rule == 'r2':
            IN, FIRST, LAST, REQ2 = W | P | SP, W | P | SP, W | P | PF, W | P | PF
        elif rule == 'r4':                  # r2 + 允许以换行结尾（':\n'、'。\n'）
            IN, FIRST, LAST, REQ2 = W | P | SP, W | P | SP, W | P | PF | NL, W | P | PF
        elif rule == 'r3':
            IN, FIRST, LAST, REQ2 = (~NL & ~WS) | SP, W | P | PF | SP, W | P | PF, W | P | PF
        else:
            raise ValueError(rule)
        IN, FIRST, LAST, REQ2 = IN & VALID, FIRST & VALID, LAST & VALID, REQ2 & VALID
        _W, _WS, _SP, _IN, _FIRST, _LAST, _REQ2 = W, WS, SP, IN, FIRST, LAST, REQ2


def shard_chars(path):
    n = 0
    for d in C.iter_jsonl(path):
        n += len(d['text'])
    return n


def w_raw(args):
    """rjieba 分词（+ 非 CJK 字母串成词 + 前导空格贴词）的 token 频次。args=(src, path, cap_tokens)"""
    src, path, cap = args
    cnt, chars, ntok = Counter(), 0, 0
    seg = _SEG
    raw = seg.raw
    att = getattr(seg, 'attach', False)
    for d in C.iter_jsonl(path):
        t = d['text']
        toks = group_letters(raw(t), att, t, _WIDE)
        chars += len(t)
        ntok += len(toks)
        cnt.update(toks)
        if cap and ntok >= cap:
            break
    return src, cnt, chars, ntok


def w_units(args):
    """当前 merge 集合下回并后的编码单元频次（与真实编码完全一致）。
    开启子词兜底时：不在"已确认集合"里的未登录词（ASCII 词/标识符、西里尔词）按 标识符切分 + 子词 拆成单元再计数。"""
    src, path = args
    cnt, chars, ntok = Counter(), 0, 0
    cut = _SEG.cut
    known, sw = _KNOWN, _SW
    update = cnt.update
    for d in C.iter_jsonl(path):
        t = d['text']
        us = cut(t)
        chars += len(t)
        if sw is not None:
            out = []
            for u in us:
                if len(u) >= 2 and u not in known and script_of(u, _WIDE) is not None:
                    out.extend(sw.split_unknown(u, known))
                else:
                    out.append(u)
            us = out
        ntok += len(us)
        update(us)
    return src, cnt, chars, ntok


def _unique(keys_list):
    if not keys_list:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint32)
    k = np.concatenate(keys_list) if len(keys_list) > 1 else keys_list[0]
    k, c = np.unique(k, return_counts=True)
    return k, c.astype(np.uint32)


_POW8 = np.array([8 ** i for i in range(8)], np.uint64)
MAX_WS_N = 8


def ws_key_tokens(key, ws_tokens):
    """空白串 n-gram 的紧凑键 -> token 序列。键 = 1<<62 | n<<58 | Σ code_i << 3i。"""
    n = int((key >> 58) & 0xF)
    body = int(key & ((1 << 58) - 1))
    toks = []
    for _ in range(n):
        toks.append(ws_tokens[body & 7])
        body >>= 3
    return tuple(toks)


def w_ngrams(args):
    """raw token 序列上的 2/3/4-gram 计数（键 = 4 个 uint16 token id 拼成的 uint64），
    外加 5–8 token 的纯空白串 n-gram（紧凑键，见 ws_key_tokens）。
    合法性：纯空白串，或 首 token ∈ FIRST、中间 ∈ IN、尾 token ∈ LAST，且首 token 若是空格则第二个必须非空白。"""
    src, path, cap = args
    tid = _TID
    WS, SP, IN, FIRST, LAST, REQ2, WSC = _WS, _SP, _IN, _FIRST, _LAST, _REQ2, _WSC
    L2, L3, L4, L5 = [], [], [], []
    chars = ntok = 0
    raw = _SEG.raw
    att = getattr(_SEG, 'attach', False)
    for d in C.iter_jsonl(path):
        t = d['text']
        toks = group_letters(raw(t), att, t, _WIDE)
        n = len(toks)
        chars += len(t)
        ntok += n
        if n >= 2:
            ids = np.array([tid.get(x, BARRIER) for x in toks], np.uint16)
            a = ids.astype(np.uint64)
            ws, sp, ok_in, first, last, req2 = WS[ids], SP[ids], IN[ids], FIRST[ids], LAST[ids], REQ2[ids]
            v2 = (ws[:-1] & ws[1:]) | (first[:-1] & last[1:] & (~sp[:-1] | req2[1:]))
            if v2.any():
                L2.append(((a[:-1] << 48) | (a[1:] << 32))[v2])
            if n >= 3:
                v3 = ((ws[:-2] & ws[1:-1] & ws[2:])
                      | (first[:-2] & ok_in[1:-1] & last[2:] & (~sp[:-2] | req2[1:-1])))
                if v3.any():
                    L3.append(((a[:-2] << 48) | (a[1:-1] << 32) | (a[2:] << 16))[v3])
            if n >= 4:
                v4 = ((ws[:-3] & ws[1:-2] & ws[2:-1] & ws[3:])
                      | (first[:-3] & ok_in[1:-2] & ok_in[2:-1] & last[3:] & (~sp[:-3] | req2[1:-2])))
                if v4.any():
                    L4.append(((a[:-3] << 48) | (a[1:-2] << 32) | (a[2:-1] << 16) | a[3:])[v4])
            if n >= 5:
                codes = WSC[ids]
                for k in range(5, min(MAX_WS_N, n) + 1):
                    win = np.lib.stride_tricks.sliding_window_view(codes, k)
                    ok = (win < 7).all(axis=1)
                    if ok.any():
                        keys = (win[ok].astype(np.uint64) * _POW8[:k]).sum(axis=1)
                        keys |= np.uint64(1 << 62) | np.uint64(k << 58)
                        L5.append(keys)
        if cap and ntok >= cap:
            break
    k2, c2 = _unique(L2)
    k3, c3 = _unique(L3)
    k4, c4 = _unique(L4)
    k5, c5 = _unique(L5)
    return src, k2, c2, k3, c3, k4, c4, k5, c5, chars, ntok


def key_tokens(key, n):
    """uint64 键 -> n 个 token id。"""
    if n == 2:
        return (int(key >> 48), int((key >> 32) & 0xFFFF))
    if n == 3:
        return (int(key >> 48), int((key >> 32) & 0xFFFF), int((key >> 16) & 0xFFFF))
    return (int(key >> 48), int((key >> 32) & 0xFFFF), int((key >> 16) & 0xFFFF), int(key & 0xFFFF))
