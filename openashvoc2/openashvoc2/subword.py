# -*- coding: utf-8 -*-
"""subword.py — 未登录词的子词兜底层（用来在英文、代码、其它拼音文字上追平并超过 BPE）。

rjieba 把 ASCII 字母数字串整体切成一个 token（`hidden_size`、`IPv4Network`、`2024`），非 ASCII 字母则逐字切（Segmenter
先把它们成词，再把一个前导空格贴到词上）。词典里没有的词以前只能按字符兜底。现在：
  1. 标识符切分（ASCII）：驼峰 / 大小写边界 / 数字边界 / 连接符
          IPv4Network → I | Pv | 4 | Network        srcStride → src | Stride
          self.traverse → self | . | traverse        564997280 → 564 | 997 | 280（数字 3 位一组，同 GPT-2）
  2. 字母段再用子词表做贪心最长匹配。子词表按文字分表：
         ascii  纯 ASCII 的字母段（英文词、代码标识符、其它语言的纯 ASCII 词）
         latin  含非 ASCII 拉丁字母的整词（señor、Straße、café、ça）
         cyr    西里尔整词
     都由 BPE 在"语料里只出现 1–2 次的残差词"上学出来。
          resighted → re | sight | ed        tarinfo → tar | info
  3. 每个子词 / 数字块 / 连接符都是一个普通编码单元：统计时计数；进头部就是 1 码，没进头部就 2 码或退回字符。
编码器对未登录词同时计算"整词 2/3 码"和"子词拆分"两条路的代价，取省的那条。
统计（stats.w_units）与编码（tokenizer._word_route）用的是同一套切法（SubwordSet.split_unknown）。
"""
import bisect
import re
import unicodedata

from .segment import _KANA_RANGES, _cjk_like, _cjk_like_wide

_PART = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]{1,3}|[^A-Za-z0-9]|.')
_WORDLIKE = re.compile(r'[A-Za-z0-9+#&._%\-]+')
_CONN = '+#&._%-'
SCRIPTS = ('ascii', 'latin', 'cyr')
# 非 ASCII 的拉丁字母：Latin-1 Supplement（À–Ö Ø–ö ø–ÿ）、Latin Extended-A/B、Latin Extended Additional、Latin Extended-D、连字
_LATIN_RANGES = ((0x00C0, 0x00D6), (0x00D8, 0x00F6), (0x00F8, 0x024F), (0x1E00, 0x1EFF), (0xA720, 0xA7FF), (0xFB00, 0xFB06))

# 宽模式（多语言版产物）按码点区间认文字：每种文字一张子词表，名字用 Unicode Script 的四位缩写
_SCRIPT_RANGES = sorted(
    [(0x0400, 0x052F, 'cyr'), (0x2DE0, 0x2DFF, 'cyr'), (0xA640, 0xA69F, 'cyr'),
     (0x0530, 0x058F, 'armn'), (0xFB13, 0xFB17, 'armn'),
     (0x0591, 0x05FF, 'hebr'), (0xFB1D, 0xFB4F, 'hebr'),
     (0x0600, 0x06FF, 'arab'), (0x0750, 0x077F, 'arab'), (0x08A0, 0x08FF, 'arab'), (0xFB50, 0xFDFF, 'arab'), (0xFE70, 0xFEFF, 'arab'),
     (0x0700, 0x074F, 'syrc'), (0x0780, 0x07BF, 'thaa'), (0x07C0, 0x07FF, 'nko'),
     (0x0900, 0x097F, 'deva'), (0xA8E0, 0xA8FF, 'deva'), (0x0980, 0x09FF, 'beng'), (0x0A00, 0x0A7F, 'guru'), (0x0A80, 0x0AFF, 'gujr'),
     (0x0B00, 0x0B7F, 'orya'), (0x0B80, 0x0BFF, 'taml'), (0x0C00, 0x0C7F, 'telu'), (0x0C80, 0x0CFF, 'knda'), (0x0D00, 0x0D7F, 'mlym'),
     (0x0D80, 0x0DFF, 'sinh'), (0x0E00, 0x0E7F, 'thai'), (0x0E80, 0x0EFF, 'laoo'), (0x0F00, 0x0FFF, 'tibt'),
     (0x1000, 0x109F, 'mymr'), (0xA9E0, 0xA9FF, 'mymr'), (0x10A0, 0x10FF, 'geor'), (0x2D00, 0x2D2F, 'geor'),
     (0x1100, 0x11FF, 'hang'), (0x3130, 0x318F, 'hang'), (0xA960, 0xA97F, 'hang'), (0xAC00, 0xD7FF, 'hang'),
     (0x1200, 0x139F, 'ethi'), (0x2D80, 0x2DDF, 'ethi'), (0x1780, 0x17FF, 'khmr'), (0x19E0, 0x19FF, 'khmr'),
     (0x0370, 0x03FF, 'gree'), (0x1F00, 0x1FFF, 'gree')]
    + [(lo, hi, 'kana') for lo, hi in _KANA_RANGES])
_SCRIPT_STARTS = [lo for lo, _, _ in _SCRIPT_RANGES]


def script_by_cp(o):
    """码点 → 文字缩写（_SCRIPT_RANGES 里的；不在表里返回 None）。"""
    i = bisect.bisect_right(_SCRIPT_STARTS, o) - 1
    if i >= 0:
        lo, hi, name = _SCRIPT_RANGES[i]
        if lo <= o <= hi:
            return name
    return None


def is_latin_ext_letter(c):
    o = ord(c)
    return 0x80 <= o <= 0xFB06 and c.isalpha() and any(lo <= o <= hi for lo, hi in _LATIN_RANGES)


def is_mark(c):
    """组合符号（Mn / Mc / Me）：宽模式里算作词的一部分（天城文、泰文、带音符的阿拉伯文 / 希伯来文）。"""
    return unicodedata.category(c)[0] == 'M'


def _cjk_like(o):
    return (0x2E80 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0xFE30 <= o <= 0xFE4F or 0xFF00 <= o <= 0xFF60
            or 0x20000 <= o <= 0x3FFFF or 0x3040 <= o <= 0x30FF or 0x31C0 <= o <= 0x31EF or 0xAC00 <= o <= 0xD7AF)


def script_of(t, wide=False):
    """未登录词属于哪张子词表：
         'ascii'  纯 ASCII 词/标识符（或其它文字的词：按字符处理，同以前）
         'latin'  含非 ASCII 拉丁字母的词（señor、Straße、naïve）
         'cyr'    西里尔词
         wide=True 时其余文字按 _SCRIPT_RANGES 返回各自的缩写（'arab'、'deva'、'kana'、'hang'……），
                  组合符号也算作词的一部分；没有对应子词表的文字走 'ascii' 的按字符路线，与默认模式相同
         None     不走子词路线（单字符、含空白/标点、CJK 类文字）
    允许带一个前导空格（' the'、 ' café'）。中文词首字符是 CJK，第一轮判断就排除。"""
    if t[:1] == ' ':
        if len(t) < 3 or t[1] == ' ':
            return None
        t = t[1:]
    if t.isascii():
        return 'ascii' if (len(t) >= 2 and _WORDLIKE.fullmatch(t)) else None
    if len(t) < 2 or (_cjk_like_wide if wide else _cjk_like)(ord(t[0])):
        return None
    has_cyr = has_lat = False
    other = None
    for c in t:
        if not (c.isalnum() or c in _CONN or (wide and is_mark(c))):
            return None
        o = ord(c)
        if (_cjk_like_wide if wide else _cjk_like)(o):
            return None
        if 0x0400 <= o <= 0x052F:
            has_cyr = True
        elif o >= 0x80 and is_latin_ext_letter(c):
            has_lat = True
        elif wide and other is None and o >= 0x80:
            other = script_by_cp(o)
    if has_cyr:
        return 'cyr'
    if has_lat:
        return 'latin'
    if wide and other:
        return other
    return 'ascii'


def is_wordlike(t, wide=False):
    return script_of(t, wide) is not None


def split_word(t):
    """标识符切分：驼峰 / 数字边界 / 连接符，数字 3 位一组。结果的拼接恒等于输入。"""
    parts = _PART.findall(t)
    assert ''.join(parts) == t, t
    return parts


class Subwords:
    """一张子词表：贪心最长匹配。"""

    def __init__(self, pieces=()):
        ps = frozenset(p for p in pieces if len(p) >= 2)
        self.set = ps
        self.max_len = max(map(len, ps)) if ps else 1
        self.n = len(ps)

    def split(self, w):
        out = []
        i, n = 0, len(w)
        S = self.set
        L = self.max_len
        while i < n:
            for l in range(min(L, n - i), 1, -1):
                p = w[i:i + l]
                if p in S:
                    out.append(p)
                    i += l
                    break
            else:
                out.append(w[i])
                i += 1
        return out


class SubwordSet:
    """按文字分表的子词集合：{'ascii': Subwords, 'latin': Subwords, 'cyr': Subwords}；宽模式可以再加别的文字（'arab'、'deva'……）。"""

    def __init__(self, tables, wide=False):
        # tables: {script: [piece, ...]} 或 {script: Subwords}
        self.t = {k: (v if isinstance(v, Subwords) else Subwords(v)) for k, v in (tables or {}).items()}
        self.wide = bool(wide)

    def pieces(self):
        return {k: sorted(v.set) for k, v in self.t.items()}

    def split_unknown(self, t, known=None):
        """未登录词 → 编码单元列表（统计时用；与编码器的 _word_route 同一套切法）。
        known：已确认的单元集合——切出来的段若在里面就保持整段（编码时它会走头部/2 码）。
        带前导空格的词：首段连空格一起做贪心匹配——表里有带空格的子词（' wh'）就用它，否则空格单独成单元（' ' + 子词）。"""
        sp = t[:1] == ' '
        if sp:
            t = t[1:]
        sc = script_of(t, self.wide)
        if sc == 'cyr' or (sc == 'latin' and 'latin' in self.t) or (self.wide and sc is not None and sc in self.t):
            sw = self.t.get(sc)
            if sw is None:
                return ([' '] if sp else []) + list(t)
            return sw.split((' ' + t) if sp else t)   # 表里有带空格的首子词（' wäh'）就连空格一起切；没有的话首段就是单独的 ' '
        parts = split_word(t)
        sw = self.t.get('ascii')
        p0 = parts[0] if parts else ''
        alpha0 = len(p0) >= 2 and p0[0].isalpha()
        known0 = alpha0 and known is not None and p0 in known
        joined = sp and not known0 and sw is not None and alpha0 and p0.isascii()
        out = [' '] if (sp and not joined) else []
        for i, p in enumerate(parts):
            if i == 0 and joined:
                out.extend(sw.split(' ' + p))
            elif len(p) >= 2 and p[0].isalpha():
                if known is not None and p in known:
                    out.append(p)
                    continue
                if sw is not None and p.isascii():
                    out.extend(sw.split(p))
                else:
                    out.append(p)                  # 拉丁扩展字母段（'Straße'，没有拉丁表时）：保持整段，编码时走头部/尾部/字符
            else:
                out.append(p)
        return out
