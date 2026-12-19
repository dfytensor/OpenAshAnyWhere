# -*- coding: utf-8 -*-
"""segment.py — OpenASHVoc2 的切分层：rjieba（jieba-rs，Rust）分词 + 短语回并。

设计要点
  1. 分词引擎用 rjieba.Jieba().cut(text, hmm)：
       - 纯中文输出与 Python jieba(HMM=True) 一致；
       - ASCII 方面比 jieba 更"整"：带连接符的串（node.js / self-attention / 2024-01-01T12）
         保持为一个 token（jieba 会在 - _ . 处切开），未知纯字母数字词两者都整体保留。
       - 速度约为 jieba 的 20 倍（单核），add_word 不降速。
     attach_space=True 时，一个空格后面的词把这个空格吸收进来（[' ', 'the'] → [' the']），与 GPT-2 系 BPE 的预切分相同：
     "词 + 前导空格" 是一个原子单元，进头部就是 1 码（新产物都开启；旧产物按 meta.attach_space=0 保持原行为）。
  2. 短语回并（merge）：把若干个相邻的 rjieba token 合并成一个编码单元。构建期统计 n-gram
     并挑选出 merge 集合 M；编码期用"从左到右贪心最长匹配"。统计与编码走同一个 cut()，
     保证词表构建时的单元频次与真实编码一致。
  3. merge 以 token 序列表示（如 ["如果", "您"]），组织成按 token 逐级嵌套的 trie：
         trie[t0] = [None, {t1: [匹配串或None, {t2: [...]}]}]
     每一级都是一次哈希已缓存的 dict 查找 + 一次列表下标，不做字符串拼接，
     所以只有首 token 命中索引才多花 1-4 次查找。
"""
import re
import threading
import unicodedata

try:
    from . import _fast                      # 可选的 C 加速（回并循环）；没有也能跑，结果完全相同
except ImportError:                          # pragma: no cover
    _fast = None

MAX_N = 4                 # 普通短语最多 4 个 rjieba token
MAX_WS = 8                # 纯空白串短语最多 8 个 token（'\n    ' 是 5 个：换行 + 4 个空格）
_SUR_SPLIT = re.compile('([\ud800-\udfff]+)')


def _load_rjieba():
    try:
        import rjieba
        return rjieba
    except Exception:          # pragma: no cover
        return None


_LETTER_CACHE = {}


def _is_lat_like_letter(c):
    """非 ASCII、非 CJK/假名/谚文 的字母（拉丁扩展、希腊、西里尔、阿拉伯、天城文、泰文……）：这些文字的词以空格分隔。"""
    v = _LETTER_CACHE.get(c)
    if v is None:
        v = unicodedata.category(c).startswith('L')
        _LETTER_CACHE[c] = v
    return v


_LAT_SCAN = re.compile('[\x80-\u2e7f]')     # 非 ASCII 且在 CJK 部首扩展区（U+2E80）以下：拉丁扩展、希腊、西里尔、阿拉伯……


def _bitmap(chars, n):
    """字符集合 → 位图（给 C / Rust 扩展用）。"""
    b = bytearray((n + 7) // 8)
    for c in chars:
        b[ord(c) >> 3] |= 1 << (ord(c) & 7)
    return b


_LAT_LETTERS = frozenset(c for c in map(chr, range(0x80, 0x2E80)) if unicodedata.category(c).startswith('L'))   # 约 1,900 个字符
_LAT_BITMAP = bytes(_bitmap(_LAT_LETTERS, 0x2E80))       # 同一张表的位图形式（给 C 扩展用）

# ---- 宽模式的成词字母表（meta.wide_letters = 1，多语言版产物用）----
# 默认模式只把 U+0080–U+2E7F 的字母（category L*）成词；带组合符号的词会在符号处断开（天城文、泰文、带音符的阿拉伯文 / 希伯来文），
# 假名、谚文在 U+2E80 以上，根本不成词。宽模式把组合符号（M*）也算进词里，再加上假名和谚文：
#   假名夹在汉字之间成段（'のテキストです'），谚文按空格分写成词（'한국어'）。默认模式的产物不受影响。
_KANA_RANGES = ((0x3041, 0x3096), (0x30A1, 0x30FA), (0x30FC, 0x30FC), (0x31F0, 0x31FF), (0xFF66, 0xFF9F))
_HANGUL_RANGES = ((0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xAC00, 0xD7FF))
_WIDE_N = 0x10000          # 位图覆盖到 U+FFFF（半角片假名在 U+FF66–FF9F）
_WIDE_LETTERS = (frozenset(c for c in map(chr, range(0x80, 0x2E80)) if unicodedata.category(c)[0] in 'LM')
                 | {chr(cp) for lo, hi in _KANA_RANGES + _HANGUL_RANGES for cp in range(lo, hi + 1)
                    if unicodedata.category(chr(cp))[0] in 'LM'})
_WIDE_BITMAP = bytes(_bitmap(_WIDE_LETTERS, _WIDE_N))
_PY_BITMAPS = {}


def py_bitmaps(wide=False):
    """给 Rust 扩展用的四张位图：(成词的非 CJK 字母, str.isalnum 0x110000 位, str.isspace 0x110000 位, CJK 类文字 0x110000 位)。
    Rust 的 unicode 库与 Python 的 isalnum / isspace 判定并不完全一致（天城文元音符号、U+001C–001F 等），
    所以按当前解释器的 Unicode 版本生成，进程内每种模式只算一次。"""
    if wide not in _PY_BITMAPS:
        def bitmap(pred, n):
            b = bytearray(n // 8)
            for cp in range(n):
                if pred(chr(cp)):
                    b[cp >> 3] |= 1 << (cp & 7)
            return bytes(b)
        _PY_BITMAPS[wide] = (_WIDE_BITMAP if wide else _LAT_BITMAP, bitmap(str.isalnum, 0x110000),
                             bitmap(str.isspace, 0x110000),
                             bitmap((lambda c: _cjk_like_wide(ord(c))) if wide else (lambda c: _cjk_like(ord(c))), 0x110000))
    return _PY_BITMAPS[wide]


def _group_letters(toks, L=None):
    out = []
    i, n = 0, len(toks)
    L = _LAT_LETTERS if L is None else L
    while i < n:
        t = toks[i]
        if len(t) == 1 and t in L:
            buf = []
            if out and out[-1].isascii() and out[-1].isalnum():
                buf.append(out.pop())
            j = i
            while j < n:
                x = toks[j]
                if len(x) == 1 and x in L:
                    buf.append(x)
                elif x.isascii() and x.isalnum():
                    buf.append(x)
                else:
                    break
                j += 1
            out.append(''.join(buf))
            i = j
        else:
            out.append(t)
            i += 1
    return out


def group_letters(toks, attach=False, text=None, wide=False):
    """rjieba 把非 ASCII 字母逐个切开（café → 'caf','é'；Привет → 6 个字符）。
    这里把连续的"非 CJK 单字符字母"连同相邻的 ASCII 字母数字串合并成一个词单元。
    attach=True 时再把一个前导空格贴到后面的词上（见 attach_space）。
    传入 text 时先用一次 C 级的正则搜索判断有没有需要成词的字母，没有就跳过逐 token 的循环（纯中文 / 纯 ASCII 文本的快路径）。
    wide=True 用宽模式的字母表（见 _WIDE_LETTERS），假名 / 谚文的词也贴空格。
    有 C 扩展（_fast.group_attach）时整段交给 C。"""
    if wide:
        if _fast is not None:
            return _fast.group_attach(toks, _WIDE_BITMAP, bool(attach), attachable_wide)
        out = _group_letters(toks, _WIDE_LETTERS)
        return attach_space(out, attachable_wide) if attach else out
    if _fast is not None:
        return _fast.group_attach(toks, _LAT_BITMAP, bool(attach), attachable)
    out = toks if (text is not None and _LAT_SCAN.search(text) is None) else _group_letters(toks)
    return attach_space(out) if attach else out


def _cjk_like(o):
    """CJK 统一表意文字 / 假名 / 谚文 / 全角字符 / 中日韩符号：这些文字的词不贴空格，也不走子词表。"""
    return (0x2E80 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0xFE30 <= o <= 0xFE4F or 0xFF00 <= o <= 0xFF60
            or 0x20000 <= o <= 0x3FFFF or 0x3040 <= o <= 0x30FF or 0x31C0 <= o <= 0x31EF or 0xAC00 <= o <= 0xD7AF)


def _in_ranges(o, ranges):
    return any(lo <= o <= hi for lo, hi in ranges)


def _cjk_like_wide(o):
    """宽模式下的 CJK 类文字：_cjk_like 去掉假名和谚文（它们当普通词处理：成词、贴空格、走各自的子词表）。"""
    if _in_ranges(o, _KANA_RANGES) or _in_ranges(o, _HANGUL_RANGES):
        return False
    return _cjk_like(o)


def attachable(t, cjk=_cjk_like):
    """词的首字符是字母/数字，且不是 CJK 类文字。
    热路径是代码里的 ' x' / ' return'：ASCII 字母数字直接返回；空格后面是标点时 isalnum() 一次就否掉，不查 Unicode 类别。"""
    c = t[0]
    if 'a' <= c <= 'z' or 'A' <= c <= 'Z' or '0' <= c <= '9':
        return True
    return c.isalnum() and ord(c) >= 0x80 and not cjk(ord(c))


def attachable_wide(t):
    return attachable(t, _cjk_like_wide)


def attach_space(toks, is_attachable=attachable):
    """把一个前导空格贴到后面的词上（与 GPT-2 系 BPE 的预切分相同）：[' ', 'the'] → [' the']。
    'a  b' → ['a', ' ', ' b']（只贴一个）；空格后面是标点/CJK/换行时保持原样。
    这样 "词 + 前导空格" 成为一个原子单元：进头部就是 1 码（BPE 里 ' the' 也是一个 token），
    而不是 "空格 1 码 + 词 1 码"。
    rjieba 的空白 token 里只有单个空格是"全空格"的（'\r\n' 是一个 token），所以用 list.index 直接跳到下一个空格，不逐 token 循环。"""
    out = []
    j, n = 0, len(toks)
    find = toks.index
    while j < n:
        try:
            k = find(' ', j)
        except ValueError:
            out.extend(toks[j:])
            break
        out.extend(toks[j:k])
        if k + 1 < n and is_attachable(toks[k + 1]):
            out.append(' ' + toks[k + 1])
            j = k + 2
        else:
            out.append(' ')
            j = k + 1
    return out


def _build_csr(seqs):
    """把回并集合（token 序列）压成 CSR 布局的整数 trie，给 C 扩展的 merge 用：
    tok_id：token → 整数；first_child[node]、child_tok[]、child_node[]：节点 node 的子节点按 token id 升序连续存放；
    phrases[node]：走到该节点时对应的完整短语串（没有则为 None）。与嵌套 dict 的 trie 表达的是同一棵树。"""
    from array import array
    tok_id = {}
    children = [{}]
    phrases = [None]
    for seq in seqs:
        node = 0
        for t in seq:
            ti = tok_id.get(t)
            if ti is None:
                ti = tok_id[t] = len(tok_id)
            ch = children[node]
            nid = ch.get(ti)
            if nid is None:
                nid = ch[ti] = len(children)
                children.append({})
                phrases.append(None)
            node = nid
        phrases[node] = ''.join(seq)
    n_nodes = len(children)
    first = array('i', bytes(4 * (n_nodes + 1)))
    ctok, cnode = array('i'), array('i')
    for node in range(n_nodes):
        first[node] = len(ctok)
        for ti, nid in sorted(children[node].items()):
            ctok.append(ti)
            cnode.append(nid)
    first[n_nodes] = len(ctok)
    return tok_id, first, ctok, cnode, phrases


class Segmenter:
    """rjieba 分词 + 短语回并。进程内懒加载引擎实例；可 pickle（引擎实例不进 pickle）。"""

    def __init__(self, merges=(), hmm=True, user_words=(), attach=False, wide=False):
        self.hmm = bool(hmm)
        self.attach = bool(attach)        # True：前导空格贴到词上（' the' 是一个原子单元）
        self.wide = bool(wide)            # True：宽模式成词（组合符号进词、假名 / 谚文成词并贴空格），见 _WIDE_LETTERS
        self.user_words = tuple((w, int(f)) for w, f in user_words)
        self._rj = None
        self._lock = threading.Lock()
        self.set_merges(merges)

    # ------------------------------------------------------------------ merges
    def set_merges(self, merges):
        """trie[t0] = [匹配串或None, {t1: [匹配串或None, {t2: [...]}]}]；每一级一次 dict 查找 + 一次列表下标。
        有 C 扩展时另建一份 CSR 布局的整数 trie（_csr），回并循环走 _fast.merge。"""
        trie = {}
        seqs = []
        for seq in merges:
            seq = tuple(seq)
            if len(seq) < 2:
                continue
            if len(seq) > MAX_N and not all(t.isspace() for t in seq):
                raise ValueError('merge 超过 %d 个 token: %r' % (MAX_N, seq))
            node = trie.get(seq[0])
            if node is None:
                node = trie[seq[0]] = [None, {}]
            for tok in seq[1:]:
                child = node[1].get(tok)
                if child is None:
                    child = node[1][tok] = [None, {}]
                node = child
            node[0] = ''.join(seq)
            seqs.append(seq)
        self._trie = trie
        self.n_merges = len(seqs)
        self._csr = _build_csr(seqs) if _fast is not None else None

    # ------------------------------------------------------------------ engine
    def _engine(self):
        rj = self._rj
        if rj is None:
            mod = _load_rjieba()
            if mod is None:
                raise RuntimeError('未安装 rjieba：pip install rjieba')
            with self._lock:
                if self._rj is None:
                    rj = mod.Jieba()
                    for w, f in self.user_words:
                        rj.add_word(w, f, None)
                    rj.cut('预热', self.hmm)
                    self._rj = rj
        return self._rj

    def raw(self, text):
        """仅 rjieba 分词（不回并）。孤立代理字符无法转 UTF-8，逐字符透传。"""
        try:
            return self._engine().cut(text, self.hmm)
        except UnicodeEncodeError:
            return self._cut_surrogates(text)

    def _cut_surrogates(self, text):
        out = []
        for i, part in enumerate(_SUR_SPLIT.split(text)):
            if not part:
                continue
            if i % 2:
                out.extend(part)                  # 代理字符段：逐字符
            else:
                out.extend(self._engine().cut(part, self.hmm))
        return out

    def cut(self, text):
        """最终编码单元序列：rjieba 分词 → 非CJK字母串成词 →（前导空格贴词）→ 贪心最长短语回并。
        回并循环有 C 实现（openashvoc2._fast，scripts/build_fast.py 编译）时走 C，否则走下面等价的 Python 循环。"""
        try:
            toks = self._engine().cut(text, self.hmm)
        except UnicodeEncodeError:
            toks = self._cut_surrogates(text)
        toks = group_letters(toks, getattr(self, 'attach', False), text, getattr(self, 'wide', False))
        trie = self._trie
        if not trie:
            return toks
        csr = getattr(self, '_csr', None)
        if _fast is not None and csr is not None and len(toks) >= 16:
            tok_id, first, ctok, cnode, phrases = csr
            return _fast.merge(toks, tok_id, first, ctok, cnode, phrases, MAX_N, MAX_WS)
        out = []
        ap = out.append
        i, n = 0, len(toks)
        g = trie.get
        while i < n:
            t = toks[i]
            root = g(t)
            if root is None:
                ap(t)
                i += 1
                continue
            best = None
            best_len = 1
            children = root[1]
            j = i + 1
            lim = i + (MAX_WS if t.isspace() else MAX_N)   # 纯空白串从空白 token 起，最多 8 个 token
            while j < n and j < lim:
                nxt = children.get(toks[j])
                if nxt is None:
                    break
                m = nxt[0]
                if m is not None:
                    best = m
                    best_len = j - i + 1
                children = nxt[1]
                j += 1
            if best is None:
                ap(t)
                i += 1
            else:
                ap(best)
                i += best_len
        return out

    # ------------------------------------------------------------------ pickle
    def __getstate__(self):
        state = self.__dict__.copy()
        state['_rj'] = None
        state['_lock'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()
