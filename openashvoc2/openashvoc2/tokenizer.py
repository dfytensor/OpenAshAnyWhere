# -*- coding: utf-8 -*-
"""tokenizer.py — OpenASHVoc2：OpenASH 代理词表编码器（升级版）。

映射逻辑与初代 OpenASHVoc 完全一致 —— 少量「数位 token」组合寻址一张巨大的词典：
    · 2 码：(ts_i, te_j) → 第 i*a + j 条
    · 3 码：(rs_i, rc_j, re_k) → 第 i*b² + j*b + k 条
区别只在于：数位不再占用字符串名（避免和 "ts1" 这类真实串冲突）、全部 Unicode 码点可寻址
（永不 unk）、词典尾部按「实测频次」排序以最大化每 token 的字节利用率。

未登录的 ASCII 词 / 代码标识符走子词兜底层（subword.py）：
    整词在尾部 → 2/3 码；否则 标识符切分（驼峰/数字 3 位/连接符）+ 便宜子词贪心最长匹配；两条路取省的。

ID 布局：
    [0, S)            special tokens（沿用初代的 35 个，id 不变：<|pad|>=0 ... <|unk|>=10）
    [S, S+H)          1 码：字符 / 词 / 短语 / 空白串 / 子词（头部，1 个 id）
    [S+H,     +a)     ts_i    2 码高位
    [..,       +a)     te_j    2 码低位        → a² 条
    [..,       +b)     rs_i    3 码高位
    [..,       +b)     rc_j    3 码中位
    [..,       +b)     re_k    3 码低位        → b³ 条
    V = S + H + 2a + 3b ；可表达词表 = H + a² + b³

产物目录（artifacts/<profile>/）：
    meta.json            布局参数与来源信息
    special.json         special tokens
    head.json            头部片段（按 id 顺序）
    merges.json          短语回并集合（token 序列的列表）
    subwords.json        子词表（可选；没有这个文件就不做子词兜底）
    tail.bin             尾部词典全文（UTF-8，条目首尾相接）
    tail_len.npy         每条的字节长度（uint32）
    via.npy              bit 打包：该条是否「按字拆开更省」（走字符而不是 3 码）
    tail_hash.npy        冷区（第 hot_k 条之后）64 位哈希，升序（uint64）
    tail_hidx.npy        与哈希对应的词典下标（uint32）
    tail_single_cp.npy   单字符条目的码点（uint32）
    tail_single_idx.npy  单字符条目的词典下标（uint32）

ghead 产物（meta.encode == "ghead"，2027-01-02 起）：
    头部换成「同语料 BPE 的片 + 其它文字的常用片」并按常用程度排序，编码不再分词、不查尾部词典，
    而是整段文本上的全局 DP：每个头部片代价 1 + rank_pen * 序号 / H（越常用越便宜），不在头部的字符走单字兜底。
    尾部文件、数位码、special id、decode 都不变（见 docs/04_results.md 的 BPB 对照）。
"""
import bisect
import hashlib
import json
import os
import re
from array import array

import numpy as np

from .segment import Segmenter, _fast, py_bitmaps
from .subword import Subwords, split_word, script_of

try:
    from . import _rs                       # 可选的 Rust 单趟编码器（rs/，scripts/build_rs.py 编译）；没有也能跑
except ImportError:                          # pragma: no cover
    _rs = None

UNK = '<|unk|>'
# 热区（预先算好 id 的尾部条数）默认取 80 万，而不是产物里记的 40 万：留出集的语料配比和统计权重不同，
# 不少常见单元排在尾部第 40–80 万名。80 万比 40 万多占约 40–80 MB/进程，留出集全文编码快 20–40%；
# 省内存用 load(name, hot_k=400000)，要更快可以 hot_k=1200000（小于产物里的 40 万会被抬到 40 万，见 __init__）。
DEFAULT_HOT_K = 800_000
DIGIT_NAMES = ('ts', 'te', 'rs', 'rc', 're')
_CONNECT = re.compile(r'([+#&._%\-]+)')
_PIECE = re.compile(r'[A-Za-z]+|[0-9]+|[^A-Za-z0-9]')      # 字母串 / 数字串 / 其它单字符
_SURROGATE = re.compile('[\ud800-\udfff]')


def _split_candidate(t, wide=False):
    """这个单元是否值得走子词路线（见 subword.script_of）：纯 ASCII 词/标识符、拉丁系字母词、西里尔词；
    宽模式（meta.wide_letters）下其它文字的词也算。中文词首字符是 CJK，第一轮判断就排除。"""
    return script_of(t, wide) is not None
ARTIFACT_FILES = ('meta.json', 'special.json', 'head.json', 'merges.json', 'tail.bin', 'tail_len.npy', 'via.npy',
                  'tail_hash.npy', 'tail_hidx.npy', 'tail_single_cp.npy', 'tail_single_idx.npy')


def h64(s):
    """进程无关的 64 位哈希（blake2b），冷区词典查找用。"""
    return int.from_bytes(hashlib.blake2b(s.encode('utf-8'), digest_size=8).digest(), 'big')


class OpenASHVoc2:
    """与初代 OpenASHVoc 同接口：encode(text)->list[int]，decode(ids)->str，token_to_id / ts0。"""

    def __init__(self, path, hot_k=None, hmm=None):
        self.path = path
        meta = json.load(open(os.path.join(path, 'meta.json'), encoding='utf-8'))
        self.meta = meta
        self.special = json.load(open(os.path.join(path, 'special.json'), encoding='utf-8'))
        self.head = json.load(open(os.path.join(path, 'head.json'), encoding='utf-8'))
        merges = json.load(open(os.path.join(path, 'merges.json'), encoding='utf-8'))
        S, H, a, b = len(self.special), len(self.head), int(meta['a']), int(meta['b'])
        assert (S, H) == (meta['S'], meta['H']), 'meta 与文件不一致'
        self.S, self.H, self.a, self.b = S, H, a, b
        self.a2, self.b2 = a * a, b * b
        self.ts_b = S + H
        self.te_b = self.ts_b + a
        self.rs_b = self.te_b + a
        self.rc_b = self.rs_b + b
        self.re_b = self.rc_b + b
        self.vocab_size = self.re_b + b
        self.ts0 = self.digit_base = self.ts_b                 # 初代 OpenASHVoc.ts0 的等价物（数位 token 起点）
        self.unk = self.special.index(UNK)
        self.agent_vocab_size = H + a * a + b ** 3
        # 对外兼容初代接口：token_to_id / id_to_token 含数位的"名字"（ts0/te12/rs3…），只用于阅读与 len()；
        # 这样 len(voc.token_to_id) + 1 == vocab_size + 1，与初代训练脚本里求 vocab_size 的写法一致。
        self._names = {}
        for nm, base, cnt in (('ts', self.ts_b, a), ('te', self.te_b, a), ('rs', self.rs_b, b), ('rc', self.rc_b, b), ('re', self.re_b, b)):
            for k in range(cnt):
                self._names[nm + str(k)] = base + k
        self.seg = Segmenter(merges, hmm=meta['hmm'] if hmm is None else bool(hmm),
                             attach=bool(meta.get('attach_space', 0)),
                             wide=bool(meta.get('wide_letters', 0)))   # 新产物：前导空格贴到词上；多语言版：宽模式成词
        self._wide = self.seg.wide
        self.n_merges = len(merges)

        # 1 码查找表：special + head（编码只用这张表）
        enc = {t: i for i, t in enumerate(self.special)}
        enc.update({t: S + i for i, t in enumerate(self.head)})
        clash = enc.keys() & self._names.keys()
        assert not clash, '头部片段与数位名字冲突: %r' % sorted(clash)[:5]
        self._enc = enc
        self.token_to_id = dict(enc)                            # 兼容初代接口：special + head + 数位名字
        self.token_to_id.update(self._names)
        self._pieces = list(self.special) + list(self.head)     # id -> piece（1 码区）

        # 尾部词典：UTF-8 字节 + 字节偏移（不整体 decode 成 str，避免 UCS-4 的 4 倍内存）
        self._tailb = open(os.path.join(path, 'tail.bin'), 'rb').read()
        lens = np.load(os.path.join(path, 'tail_len.npy'))
        N = int(len(lens))
        self.N = N
        off = np.zeros(N + 1, np.int64)
        np.cumsum(lens.astype(np.int64), out=off[1:])
        assert int(off[-1]) == len(self._tailb), 'tail.bin 与 tail_len.npy 不一致'
        self._off = array('q', off) if int(off[-1]) >= 2 ** 31 else array('i', off.astype(np.int32).tobytes())
        via = np.unpackbits(np.load(os.path.join(path, 'via.npy')), count=N)[:N].astype(bool)
        self._via = via
        cps = np.load(os.path.join(path, 'tail_single_cp.npy'))
        idxs = np.load(os.path.join(path, 'tail_single_idx.npy'))
        tbl = np.full(0x110000, -1, np.int32)
        tbl[cps] = idxs
        self._cptab = array('i', tbl.tobytes())                 # 码点 -> 尾部下标（-1 表示不存在）
        # ghead 产物（meta.encode == 'ghead'，2027-01-02）：编码是整段文本上的全局 DP（见 _encode_global），只用头部片 + 单字兜底，
        # 不查尾部词典 —— 热区表和冷区哈希表都不建（省内存和加载时间）。尾部文件照旧保留：单字兜底（_char）和 decode 不变。
        self.ghead = meta.get('encode') == 'ghead'
        if self.ghead:
            K = 0
        else:
            # 热区不能小于产物里记的 hot_k：冷区哈希表是从第 meta['hot_k'] 条开始的，比它靠前的尾部条目只存在于热区
            K = DEFAULT_HOT_K if hot_k is None else int(hot_k)
            K = max(0, min(max(K, int(meta['hot_k'])), N))
        self.hot_k = K
        for i in range(K):
            enc[self.piece(i)] = self._ids_for_tail(i)
        if self.ghead:
            self._hashes, self._hidx = array('Q'), array('I')
        else:
            self._hashes = array('Q', np.load(os.path.join(path, 'tail_hash.npy')).tobytes())     # 升序 uint64 哈希
            self._hidx = array('I', np.load(os.path.join(path, 'tail_hidx.npy')).astype(np.uint32).tobytes())
        self._cold_cache = {}
        self._miss = set()                 # 诊断/加速：冷区查不到的单元（负缓存）
        self._word_cache = {}              # 未登录词的子词路线缓存
        self._ucache = {}                  # 每个未命中单元的最终 id 元组（见 _slow）
        self.n_cold = 0                     # 诊断：冷区查找次数
        sw_path = os.path.join(path, 'subwords.json')
        self._sw = {}
        self._sw_ids = {}
        self._sw_orig = {}
        if os.path.exists(sw_path):
            self._init_subwords(json.load(open(sw_path, encoding='utf-8')))
        # 全局 DP 的表（ghead 产物）：{片: id}，只收 1..max_piece 字符的头部片；代价 = 1 + rank_pen * id序 / H
        self._gpieces = None
        if self.ghead:
            self._gmp = int(meta.get('max_piece', 20))
            self._gpieces = {t: i for i, t in enumerate(self._pieces) if i >= S and 1 <= len(t) <= self._gmp}
            self._gpre = {t[:l] for t in self._gpieces for l in range(1, len(t))}   # 所有片的真前缀：DP 里用来提前终止内层循环
            self._gH = max(1, len(self._pieces))          # 与 s13_exp_tokenizer 的实验编码器同一口径：代价里的序号用 id、分母用 S+H
            self._grp = float(meta.get('rank_pen', 2.0))
            self._gcc = float(meta.get('char_cost', 2.5))
            # C 扩展里的同一套 DP（逐个决策相同）；没有新版的 _fast 时为 None，走纯 Python
            self._gtab = _fast.ghead_table(self._gpieces) if (_fast is not None and hasattr(_fast, 'ghead_table')) else None
        # Rust 单趟编码器（可选）：表只建一份在 Rust 侧（约 45 MB），_enc 仍是 _slow 路线的唯一来源
        self._rs = None if self.ghead else (self._build_rs(merges) if _rs is not None else None)

    def _build_rs(self, merges=None):
        """建 Rust 侧的编码器：jieba 实例 + 回并 trie + 单元 → id 表。merges 省略时从 self.seg 的 trie 还原（反 pickle 之后）。"""
        if merges is None:
            merges = []
            stack = [((), self.seg._trie)]
            while stack:
                pre, node = stack.pop()
                for t, ch in node.items():
                    seq = pre + (t,)
                    if ch[0] is not None:
                        merges.append(list(seq))
                    stack.append((seq, ch[1]))
        lat, alnum, space, cjk = py_bitmaps(self.seg.wide)
        return _rs.Encoder(self.seg.hmm, self.seg.attach, merges, self._enc, self.vocab_size, lat, alnum, space, cjk)

    # ------------------------------------------------------------------ 基本属性
    @property
    def id_to_token(self):
        """id -> 名称（数位用 ts3 / te12 这类名字，仅用于阅读；初代接口兼容）。"""
        return {i: t for t, i in self.token_to_id.items()}

    def is_digit(self, i):
        """该 id 是否为数位 token（流式解码时需要暂存）。"""
        return i >= self.ts_b

    def piece(self, idx):
        """尾部词典第 idx 条。"""
        return self._tailb[self._off[idx]:self._off[idx + 1]].decode('utf-8')

    def stats(self):
        return {'vocab_size': self.vocab_size, 'S': self.S, 'H': self.H, 'a': self.a, 'b': self.b,
                'tail': self.N, 'hot_k': self.hot_k, 'merges': self.n_merges,
                'addressable': self.agent_vocab_size, 'subwords': dict(getattr(self, '_sw_orig', {})),
                **({'encode': 'ghead', 'rank_pen': self._grp, 'max_piece': self._gmp} if self.ghead else {})}

    # ------------------------------------------------------------------ 尾部寻址
    def _ids_for_tail(self, i):
        if self._via[i]:
            return tuple(self._enc[c] for c in self.piece(i))
        if i < self.a2:
            return (self.ts_b + i // self.a, self.te_b + i % self.a)
        j = i - self.a2
        hi, r = divmod(j, self.b2)
        mid, lo = divmod(r, self.b)
        return (self.rs_b + hi, self.rc_b + mid, self.re_b + lo)

    def _cold(self, s):
        """冷区查找：64 位哈希 + 二分 + 按字节核对；返回 id 元组或 None。二分和核对有 C 实现（_fast.cold_lookup）。"""
        v = self._cold_cache.get(s)
        if v is not None:
            return v
        if s in self._miss:
            return None
        self.n_cold += 1
        h = h64(s)
        if _fast is not None:
            idx = _fast.cold_lookup(h, s, self._hashes, self._hidx, self._off, self._tailb)
        else:
            hs = self._hashes
            i = bisect.bisect_left(hs, h)
            idx = -1
            if i < len(hs) and hs[i] == h and self.piece(self._hidx[i]) == s:
                idx = self._hidx[i]
        if idx >= 0:
            v = self._ids_for_tail(idx)
            if len(self._cold_cache) < 300000:
                self._cold_cache[s] = v
            return v
        if len(self._miss) < 300000:
            self._miss.add(s)
        return None

    def _char(self, c, ids):
        v = self._enc.get(c)
        if v is not None:
            if v.__class__ is int:
                ids.append(v)
            else:
                ids += v
            return
        k = self._cptab[ord(c)] if ord(c) < 0x110000 else -1
        if k < 0:
            ids.append(self.unk)
            return
        ids += self._ids_for_tail(k)

    @staticmethod
    def _emit(v, ids):
        if v.__class__ is int:
            ids.append(v)
        else:
            ids += v

    def _ids_of(self, u):
        """单元 u 在 头部/热区/冷区 里的 id 列表；都不在返回 None。"""
        v = self._enc.get(u)
        if v is not None:
            return [v] if v.__class__ is int else list(v)
        v = self._cold(u)
        return None if v is None else list(v)

    def _init_subwords(self, tables):
        """tables: {'ascii': [...], 'cyr': [...]}（兼容旧的列表格式 = 只有 ascii）。
        每张表只保留"便宜"的子词：在头部（1 id），或 ≥3 字符且走 2 码（2 id < 字符数）。
        贪心最长匹配只在便宜子词里选，避免选中一个要按字符兜底的长子词。"""
        if isinstance(tables, list):
            tables = {'ascii': tables}
        for sc, pieces in tables.items():
            ok = {}
            for p in pieces:
                if len(p) < 2:
                    continue
                v = self._enc.get(p)
                if v is None:
                    v = self._cold(p)
                if v is None:
                    continue
                if v.__class__ is int:
                    ok[p] = (v,)
                elif v[0] >= self.ts_b and len(v) == 2 and len(p) >= 3:       # 2 码（不是 via 拆字）
                    ok[p] = tuple(v)
            self._sw[sc] = Subwords(ok.keys())
            self._sw_ids[sc] = ok
            self._sw_orig[sc] = len(pieces)

    def _greedy(self, sc, p):
        """用 sc 这张便宜子词表对 p 做贪心最长匹配；没命中的字符走 _char。"""
        ok = self._sw_ids.get(sc)
        out = []
        if not ok:
            for c in p:
                self._char(c, out)
            return out
        L = self._sw[sc].max_len
        i, n = 0, len(p)
        while i < n:
            for l in range(min(L, n - i), 1, -1):
                v = ok.get(p[i:i + l])
                if v is not None:
                    out += v
                    i += l
                    break
            else:
                self._char(p[i], out)
                i += 1
        return out

    def _piece_ids(self, p):
        """标识符切分后的一个段（字母段 / 数字块 / 连接符）→ id 列表。字母段没登录时再按便宜子词贪心切。"""
        v = self._ids_of(p)
        if v is not None:
            return v
        out = []
        if len(p) == 1 or not p[0].isalpha():
            for c in p:
                self._char(c, out)                      # ASCII 可见字符都在头部；非 ASCII 字符走头部/尾部
            return out
        if p.isascii():
            return self._greedy('ascii', p)
        for c in p:                                     # 拉丁扩展字母段（'Straße'）：保持整段字符
            self._char(c, out)
        return out

    def _word_route(self, t):
        """未登录词的子词路线（与 SubwordSet.split_unknown 是同一套切法）。
        带前导空格：首段连空格一起做贪心匹配——便宜子词里有 ' wh' 这类带空格的子词就用它，否则空格自己占 1 码。
        ASCII/其它：标识符切分 → 每段 头部/2 码/子词；拉丁扩展（señor、Straße）：拉丁子词表整词贪心；西里尔：西里尔子词表整词贪心。"""
        sp = t[:1] == ' '
        if sp:
            t = t[1:]
        sc = script_of(t, self._wide)
        if sc == 'cyr' or (sc == 'latin' and 'latin' in self._sw_ids) or (self._wide and sc is not None and sc in self._sw_ids):
            # 带前导空格时连空格一起贪心：便宜子词里有 ' wäh' 这类带空格的首子词就用它，否则 _greedy 会把空格单独编成 1 码
            # （宽模式下其它文字的表也走这里：' وال'、' の'……）
            return self._greedy(sc, (' ' + t) if sp else t)
        parts = split_word(t)
        p0 = parts[0] if parts else ''
        out = []
        i0 = 0
        if sp and 'ascii' in self._sw_ids and len(p0) >= 2 and p0[0].isalpha() and p0.isascii():
            a = [self._enc[' ']] + self._piece_ids(p0)          # 空格单独 1 码 + 首段（头部/2 码/子词）
            b = self._greedy('ascii', ' ' + p0)                 # 首段连空格一起贪心（' wh' + 'ales'）
            out += b if len(b) < len(a) else a
            i0 = 1
        elif sp:
            out.append(self._enc[' '])
        for p in parts[i0:]:
            out += self._piece_ids(p)
        return out

    def _slow(self, t, ids):
        """单元不在头部/热区时的路线（冷区 2/3 码、子词拆分、按字符兜底）。结果按单元缓存：
        同一个单元第二次出现就只是一次 dict 查找 + 一次 list.extend。"""
        c = self._ucache.get(t)
        if c is None:
            tmp = []
            self._slow_calc(t, tmp)
            c = tuple(tmp)
            if len(self._ucache) < 1_000_000:
                self._ucache[t] = c
        ids += c

    def _slow_calc(self, t, ids):
        if _SURROGATE.search(t):              # 孤立代理字符：不可 UTF-8 编码，按 <|unk|> 处理
            for c in t:
                if '\ud800' <= c <= '\udfff':
                    ids.append(self.unk)
                else:
                    self._char(c, ids)
            return
        best = self._cold(t)                  # 路线 A：整词走尾部 2/3 码
        if self._sw and len(t) >= 2 and _split_candidate(t, self._wide):
            alt = self._word_cache.get(t)     # 路线 B：子词拆分（结果缓存）
            if alt is None:
                alt = self._word_route(t)
                if len(self._word_cache) < 200000:
                    self._word_cache[t] = alt
            if best is None or len(alt) < len(best):
                best = alt
        if best is not None:
            ids += best
            return
        if t.isascii():
            enc = self._enc
            for piece in _CONNECT.split(t):
                if not piece:
                    continue
                if len(piece) == 1:
                    self._char(piece, ids)
                    continue
                v = enc.get(piece)
                if v is None:
                    v = self._cold(piece)
                if v is not None:
                    self._emit(v, ids)
                    continue
                for sub in _PIECE.findall(piece):
                    if len(sub) == 1:
                        self._char(sub, ids)
                        continue
                    v = enc.get(sub)
                    if v is None:
                        v = self._cold(sub)
                    if v is not None:
                        self._emit(v, ids)
                    else:
                        for c in sub:
                            self._char(c, ids)
            return
        for c in t:
            self._char(c, ids)

    # ------------------------------------------------------------------ encode
    def encode(self, text):
        """文本 -> token id 列表（无损：decode(encode(x)) == x，孤立代理字符除外）。
        有 Rust 单趟编码器时整段交给它（热循环不持有 GIL，多线程可以并行）；结果与下面的 C / Python 路径逐 id 相同。
        ghead 产物：整段文本上的全局 DP（_encode_global），不分词、不查尾部词典。"""
        if self.ghead:
            return self._encode_global(text)
        rs = self._rs
        if rs is not None:
            try:
                return rs.encode(text, self._slow)
            except UnicodeEncodeError:          # 孤立代理字符：rjieba 同样切不了，走下面的逐段回退
                pass
        toks = self.seg.cut(text)
        if _fast is None or not toks:
            return self._encode_py(toks)
        return _fast.map_ids(toks, self._enc, self._ucache, self._slow)

    def encode_u32(self, text):
        """同 encode，但 id 以小端 uint32 打包成 bytes（np.frombuffer(x, np.uint32) 直接可用）。落盘流水线用。"""
        rs = self._rs
        if rs is not None:
            try:
                return rs.encode_u32(text, self._slow)
            except UnicodeEncodeError:
                pass
        return array('I', self.encode(text)).tobytes()

    def _encode_py(self, toks):
        """纯 Python 的映射循环（没有 C 扩展时的回退路径；与 C 版逐 id 相同）。"""
        ids = []
        enc = self._enc
        slow = self._slow
        for t in toks:
            v = enc.get(t)
            if v is None:
                slow(t, ids)
            elif v.__class__ is int:
                ids.append(v)
            else:
                ids += v
        return ids

    def _encode_global(self, text):
        """ghead 产物的编码：整段文本上的动态规划，不依赖分词单元边界。
        每个头部片 1 个 token，代价 1 + rank_pen * id / (S+H) —— 头部按常用程度排序，所以越常用的片越便宜；
        不在头部的字符走单字兜底（2–3 个数位码），代价 char_cost。头部里的单字永远比兜底省，不走兜底。
        片长上限 meta.max_piece。有 C 扩展时走 _fast.ghead_dp（结果相同，快循环不持有 GIL），没有就是纯 Python（约 0.9 M 字符/s）。"""
        n = len(text)
        if n == 0:
            return []
        tab = self._gtab
        if tab is not None:                                # C 版：结果与下面的纯 Python 版逐 id 相同，快循环不持有 GIL
            out = []
            for v in _fast.ghead_dp(text, tab, self._gH, self._gmp, self._gcc, self._grp):
                if v >= 0:
                    out.append(v)
                else:
                    self._char(text[-v - 1], out)
            return out
        pieces, get = self._gpieces, self._gpieces.get
        pre = self._gpre
        H, maxp, char_cost, rank_pen = self._gH, self._gmp, self._gcc, self._grp
        INF = float('inf')
        best = [INF] * (n + 1)
        back = [0] * (n + 1)
        best[0] = 0.0
        for i in range(n):
            bi = best[i]
            if bi == INF:
                continue
            end = n if n - i <= maxp else i + maxp
            j = i + 1
            while j <= end:
                s = text[i:j]
                k = get(s)
                if k is not None:
                    c = bi + 1.0 + rank_pen * k / H
                    if c < best[j]:
                        best[j] = c
                        back[j] = i
                if s not in pre:                      # 没有任何片以它为前缀：再长也不可能有片
                    break
                j += 1
            if text[i] not in pieces:                 # 头部单字永远比兜底的数位码（2–3 个 token）省；只有不在头部的字才走兜底
                c = bi + char_cost
                if c < best[i + 1]:
                    best[i + 1] = c
                    back[i + 1] = i
        segs = []
        j = n
        while j > 0:
            i = back[j]
            if i + 1 == j and text[i] not in pieces:
                tmp = []
                self._char(text[i], tmp)
                segs.append(tmp)
            else:
                segs.append([pieces[text[i:j]]])
            j = i
        segs.reverse()
        return [x for seg in segs for x in seg]

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    # ------------------------------------------------------------------ decode
    def decode(self, ids):
        """token id 列表 -> 文本。非法/悬空的数位 id 会被安全跳过。"""
        if _fast is not None:
            return _fast.decode(ids, self._pieces, self._tailb, self._off, self.S, self.H, self.a, self.b, self.N)
        out = []
        ap = out.append
        pieces = self._pieces
        n1 = self.ts_b
        a, b, b2 = self.a, self.b, self.b2
        ts_b, te_b, rs_b, rc_b, re_b = self.ts_b, self.te_b, self.rs_b, self.rc_b, self.re_b
        tb, off = self._tailb, self._off
        a2 = self.a2
        N = self.N
        st = 0          # 0 无 / 1 已有 ts / 2 已有 rs / 3 已有 rs,rc
        x = y = 0
        for i in ids:
            i = int(i)
            if i < n1:
                ap(pieces[i] if 0 <= i < len(pieces) else '')
                st = 0
                continue
            if i < te_b:                      # ts
                x = i - ts_b
                st = 1
            elif i < rs_b:                    # te
                if st == 1 and x < a:
                    k = x * a + (i - te_b)
                    if k < N:
                        ap(tb[off[k]:off[k + 1]].decode('utf-8'))
                st = 0
            elif i < rc_b:                    # rs
                x = i - rs_b
                st = 2
            elif i < re_b:                    # rc
                if st == 2:
                    y = i - rc_b
                    st = 3
                else:
                    st = 0
            else:                             # re
                if st == 3 and x < b and y < b:
                    k = a2 + x * b2 + y * b + (i - re_b)
                    if k < N:
                        ap(tb[off[k]:off[k + 1]].decode('utf-8'))
                st = 0
        return ''.join(out)

    def decoder(self):
        """流式解码器：push(id) 返回当前可安全输出的文本，flush() 收尾。"""
        return IncrementalDecoder(self)

    # ------------------------------------------------------------------ pickle
    def __getstate__(self):
        state = self.__dict__.copy()
        state['_cold_cache'] = {}
        state['_miss'] = set()
        state['_word_cache'] = {}
        state['_ucache'] = {}
        state['_rs'] = None                 # Rust 对象不能 pickle；反 pickle 时重建
        state['_gtab'] = None               # ghead 的 C 表（capsule）也不能 pickle；反 pickle 时重建
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._rs = None if getattr(self, 'ghead', False) else (self._build_rs() if _rs is not None else None)
        if getattr(self, 'ghead', False) and getattr(self, '_gpieces', None) is not None:
            self._gtab = _fast.ghead_table(self._gpieces) if (_fast is not None and hasattr(_fast, 'ghead_table')) else None


class IncrementalDecoder:
    """逐 id 的流式解码（生成时用）：数位 token 未凑齐时返回空串，凑齐再吐词；
    悬空/非法数位与 decode() 一样被静默丢弃，所以 ''.join(push(i)) == decode(ids)。"""

    def __init__(self, voc):
        self.v = voc
        self.st = 0
        self.x = 0
        self.y = 0

    def push(self, i):
        i = int(i)
        v = self.v
        if i < v.ts_b:
            self.st = 0
            return v._pieces[i] if 0 <= i < len(v._pieces) else ''
        if i < v.te_b:                      # ts
            self.st, self.x = 1, i - v.ts_b
            return ''
        if i < v.rs_b:                      # te
            s = ''
            if self.st == 1 and self.x < v.a:
                k = self.x * v.a + (i - v.te_b)
                if k < v.N:
                    s = v.piece(k)
            self.st = 0
            return s
        if i < v.rc_b:                      # rs
            self.st, self.x = 2, i - v.rs_b
            return ''
        if i < v.re_b:                      # rc
            if self.st == 2:
                self.st, self.y = 3, i - v.rc_b
            else:
                self.st = 0
            return ''
        s = ''                              # re
        if self.st == 3 and self.x < v.b and self.y < v.b:
            k = v.a2 + self.x * v.b2 + self.y * v.b + (i - v.re_b)
            if k < v.N:
                s = v.piece(k)
        self.st = 0
        return s

    def flush(self):
        self.st = 0
        return ''
