# -*- coding: utf-8 -*-
"""s13_exp_tokenizer.py — 实验用的"改道"分词器：产物、切分都不变，只改"不在头部里的单元"怎么编码，以及（可选）头部里放什么。

背景（2027-01-01，GPU 上的 BPB 对照）：模型放大到 2,570 万参数、训练 1 亿 token 后，OpenASHVoc2 u16_ml 的 BPB 比同语料
同预算的 BPE 65k 差 15%。u16_ml 的训练文本里有 41% 的字节走的是"尾部词典 2 码"（ts657, te632 这种查词典的数位码），
这些码只反映词条排在第几位，对模型来说没有可学的规律；BPE 把同样的内容切成高频子词。

路线（mode）：
  sub                  不用尾部词典的数位码：不在头部里的单元，用动态规划切成尽量少的"头部词条"（头部里的词、子词、单字），
                       切法一样时偏向更靠前（节省量更大）的词条。头部里没有的单字仍按原来的路线（字符兜底）。
  subc<目标数>         sub + 先把常用汉字换进头部，直到头部里有 <目标数> 个汉字（默认 4400，和同语料 BPE 65k 相当）。
  subc<目标数>w<条数>  再把尾部最靠前（最常用）的 <条数> 个 2–4 字中文词换进头部。
                       换入的代价是顶掉"在训练样本的 sub 路线下使用次数最少"的非汉字头部词条。
  head:<名字>          直接加载 data/bpb/heads/<profile>_<名字>.json 里的头部词表（必须是 H 条，不改产物），
                       例如 exp:u16_ml:head:bpe62618。
  ghead:<名字>         同 head:<名字>，但 DP 在整段文本上做（跨分词单元边界，能直接用 BPE 式带空格子词）。
                        可选参数（2027-01-02 加）：ghead:<名字>:lp<数>:rp<数>:cc<数>:mp<数>:ct<名字> —— lp 每多一个字符的代价（默认 0）、
                        rp 头部排序惩罚（默认 0.5）、cc 兜底单字代价（默认 2.5）、mp 最长片（默认 20）、ct 每个片一个查表代价
                        （data/bpb/head_cache/<名字>.json，见 ExpVoc）；不写时与之前完全一样。
                        rp 越大，DP 越偏向头部里靠前（更常用）的片：rp2.0 时同语料 BPE 65k 的字节/token 基本持平（见 docs/04_results.md）。
                        头部里的单字永远不走数位码兜底（兜底只给不在头部的字）。
  <空>                 原样（对照组，等同 voc2:<profile>）

产物文件、映射逻辑、special id 都不动；"换进头部"只改内存里的 _pieces / _enc。只有纯 Python 实现（实验用，约 0.3–1.1 M 字符/s）。
在 s10a 里用名字 exp:<profile>:<mode> 引用，例如 exp:u16_ml:sub、exp:u16_ml:subc4400w8000。"""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402

INF = float('inf')
MODE_RE = re.compile(r'^sub(c(\d*))?(w(\d+))?(a(\d+))?$')


def _is_cjk_char(c):
    o = ord(c)
    return 0x3400 <= o <= 0x9FFF or 0x20000 <= o <= 0x323AF or 0xF900 <= o <= 0xFAFF


def _is_cjk(s):
    return bool(s) and all(_is_cjk_char(c) for c in s)


class ExpVoc:
    def __init__(self, voc, mode, max_piece=20, char_cost=2.5, rank_pen=0.5, artifact_dir=None, sample_chars=6_000_000):
        self.voc, self.mode = voc, mode
        self.vocab_size = voc.vocab_size
        self.max_piece, self.char_cost, self.rank_pen = max_piece, char_cost, rank_pen
        self.promoted, self.promote_info = [], {}
        self.global_dp = mode.startswith('ghead:')
        self.len_pen = 0.0
        self.cost_stem = None
        self._cost = None
        if mode.startswith('head:') or self.global_dp:
            assert artifact_dir, 'head: mode needs the artifact directory'
            rest = mode.split(':', 1)[1]
            if self.global_dp and mode.count(':') >= 2 and not (os.path.isabs(rest) or rest.endswith('.json')):
                # ghead:<名字>:lp0.2:rp1.0:cc2.5:mp20 —— 全局 DP 的代价参数（名字也可以是 .json 的绝对路径，此时没有参数）
                parts = mode.split(':')
                for opt in parts[2:]:
                    k2, v2 = opt[:2], opt[2:]
                    if k2 == 'lp':
                        self.len_pen = float(v2)              # 每多一个字符加多少代价（>0：少合并、字节/token 下降）
                    elif k2 == 'rp':
                        self.rank_pen = float(v2)
                    elif k2 == 'cc':
                        self.char_cost = float(v2)
                    elif k2 == 'mp':
                        self.max_piece = int(v2)
                    elif k2 == 'ct':                            # ct<名字>：每个头部片一个固定代价，读 data/bpb/head_cache/<名字>.json
                        self.cost_stem = v2                    #   （{"costs": {片: 代价}, "default": 代价}；此时 rp 仍叠加）
                    else:
                        raise ValueError('unknown ghead option %r in %r' % (opt, mode))
                self.promote_info['ghead_opts'] = parts[2:]
                self._load_head(parts[1], artifact_dir)
            else:
                self._load_head(mode.split(':', 1)[1], artifact_dir)
        else:
            m = MODE_RE.match(mode)
            assert m, 'unknown mode %r' % mode
            if m.group(2) is not None or m.group(4) or m.group(6):
                assert artifact_dir, 'promotions need the artifact directory'
                docs = self._sample_docs(sample_chars)
                if m.group(2) is not None:
                    add = self._char_candidates(int(m.group(2) or 4400), artifact_dir)
                    self._swap(add, 'chars', docs)
                if m.group(4):
                    add = self._word_candidates(int(m.group(4)))
                    self._swap(add, 'words', docs)
                if m.group(6):                              # suba<条数>：按"在 sub 路线下还缺多少次"把最常缺的字符（任何文字）换进头部
                    add = self._missing_candidates(int(m.group(6)), docs)
                    self._swap(add, 'autochars', docs)
        self._pieces = {s: i for i, s in enumerate(voc._pieces) if i >= voc.S and 1 <= len(s) <= max_piece}
        if self.cost_stem:
            # ct<名字>：片 p 的代价 = costs[p]（没列出的用 default），再加 rp * k / H 的排序项
            obj = json.load(open(os.path.join(C.DATA, 'bpb', 'head_cache', '%s.json' % self.cost_stem), encoding='utf-8'))
            costs, dflt = obj['costs'], float(obj.get('default', 9.5))
            self._cost = [dflt] * len(voc._pieces)
            for s, i in self._pieces.items():
                c2 = costs.get(s)
                if c2 is not None:
                    self._cost[i] = float(c2)
            self._cost_default = dflt
            self.promote_info['cost_table'] = self.cost_stem
        self._H = max(1, len(voc._pieces))
        self._gpre = {s[:l] for s in self._pieces for l in range(1, len(s))}   # 所有片的真前缀（全局 DP 提前终止用）
        self._cache = {}
        self._sources = getattr(self, '_sources', {})

    def _load_head(self, name, artifact_dir):
        """head:<名字>：从 data/bpb/heads/<profile>_<名字>.json 读一整套头部（长度必须等于产物 H）。"""
        profile = os.path.basename(os.path.normpath(artifact_dir))
        p = name if os.path.isabs(name) or name.endswith('.json') else os.path.join(
            C.DATA, 'bpb', 'heads', '%s_%s.json' % (profile, name))
        obj = json.load(open(p, encoding='utf-8'))
        head = obj['head'] if isinstance(obj, dict) else obj
        voc = self.voc
        assert len(head) == voc.H, 'head 长度 %d != 产物 H %d' % (len(head), voc.H)
        assert len(set(head)) == len(head), 'head 有重复词条'
        names = set(voc._names)
        clash = set(head) & names
        assert not clash, 'head 与数位名字冲突: %r' % sorted(clash)[:5]
        voc.head = list(head)
        voc._pieces = list(voc.special) + list(head)
        enc = {t: i for i, t in enumerate(voc.special)}
        enc.update({t: voc.S + i for i, t in enumerate(head)})
        voc._enc = enc
        self.promote_info['head'] = p

    # ---- 头部换血 -------------------------------------------------------------------------
    @staticmethod
    def _sample_docs(sample_chars):
        docs, n = [], 0
        for d in C.iter_jsonl(os.path.join(C.DATA, 'bpb', 'train_docs.jsonl')):
            docs.append(d['text'])
            n += len(d['text'])
            if n >= sample_chars:
                break
        return docs

    def _char_candidates(self, target, artifact_dir):
        """u16_ml 的头部只有 1,558 个汉字（同语料 BPE 65k 有 4,423 个），其余汉字每个要 3 个数位码。
        尾部单字条目是按词典顺序排的（= 节省量从大到小），取排最前的、还不在头部里的汉字。"""
        import numpy as np
        head = set(self.voc._pieces[self.voc.S:])
        cps = np.load(os.path.join(artifact_dir, 'tail_single_cp.npy'))
        add = [chr(int(c)) for c in cps if _is_cjk_char(chr(int(c))) and chr(int(c)) not in head]
        return add[:max(0, target - sum(1 for s in head if len(s) == 1 and _is_cjk_char(s)))]

    def _word_candidates(self, k, scan=400_000):
        """尾部词条按节省量从大到小；取还不在头部里的 2–4 字纯中文词的前 k 个。"""
        voc = self.voc
        head = set(voc._pieces[voc.S:])
        out = []
        for i in range(min(scan, voc.N)):
            s = voc.piece(i)
            if 2 <= len(s) <= 4 and s not in head and _is_cjk(s):
                out.append(s)
                if len(out) >= k:
                    break
        return out

    def _missing_candidates(self, k, docs):
        """在当前的 sub 路线下，不在头部里的字符每个要 2–3 个数位码；按它们在样本里出现的次数从多到少取前 k 个。"""
        enc0 = self.voc._enc
        missing = Counter()
        for t in docs:
            for u in self.voc.seg.cut(t):
                if isinstance(enc0.get(u), int):        # 整单元在头部：不会走到单字兜底
                    continue
                missing.update(c for c in u if not isinstance(enc0.get(c), int))
        return [c for c, _ in missing.most_common(k)]

    def _swap(self, add, label, docs, any_script=False):
        """把 add 里的词条换进头部，顶掉"在训练样本的 sub 路线下使用次数最少"的头部词条（默认只顶掉非中文的）。"""
        if not add:
            self.promote_info[label] = {'added': 0}
            return
        voc, pieces, S = self.voc, self.voc._pieces, self.voc.S
        probe = ExpVoc(voc, 'sub', self.max_piece, self.char_cost, self.rank_pen)     # 换入之前的路线，用来统计使用次数
        usage = Counter()
        for t in docs:
            usage.update(i for i in probe.encode(t) if i >= S)
        single_head = {pieces[i] for i in range(S, len(pieces)) if len(pieces[i]) == 1}
        cptab = voc._cptab

        def can_evict(i):
            """单字词条不动；多字词条里的每个字必须还能编码（头部单字或尾部单字表），否则会丢字变成 unk。"""
            s = pieces[i]
            if len(s) <= 1 or not s.strip() or (not any_script and _is_cjk(s)):
                return False
            for ch in s:
                if ch in single_head:
                    continue
                if cptab[ord(ch)] < 0 if ord(ch) < 0x110000 else True:
                    return False
            return True

        evictable = [i for i in range(S, len(pieces)) if can_evict(i)]
        evictable.sort(key=lambda i: (usage.get(i, 0), i))
        evict = evictable[:len(add)]
        enc = voc._enc
        for i, s in zip(evict, add):
            old = pieces[i]
            pieces[i] = s
            if enc.get(old) == i:
                del enc[old]
            enc[s] = i                                    # 覆盖尾部给这个词条分配的数位码
            self.promoted.append((label, old, usage.get(i, 0), s))
        us = [u for lb, _, u, _ in self.promoted if lb == label]
        self.promote_info[label] = {'added': len(evict), 'evicted_usage_max': max(us, default=0), 'evicted_usage_sum': sum(us)}

    # ---- 编码 -----------------------------------------------------------------------------
    def _route(self, u):
        c = self._cache.get(u)
        if c is not None:
            return c
        voc, out = self.voc, []
        n = len(u)
        best = [0.0] + [INF] * n
        back = [0] * (n + 1)
        pieces = self._pieces
        for i in range(n):
            if best[i] == INF:
                continue
            for j in range(i + 1, min(n, i + self.max_piece) + 1):
                k = pieces.get(u[i:j])
                if k is not None:
                    c = best[i] + 1.0 + self.rank_pen * k / self._H          # 每个 piece 1 个 token；越靠后的头部词条加一点点惩罚
                    if c < best[j]:
                        best[j], back[j] = c, i
            if best[i + 1] == INF or u[i] not in pieces:                     # 单字不在头部：走原来的字符兜底（2–3 码或 unk）
                c = best[i] + self.char_cost
                if c < best[i + 1]:
                    best[i + 1], back[i + 1] = c, i
        segs = []                                # 从后往前收集每段的 id 列表，最后整体翻转（单字兜底可能是 2–3 个 id，内部顺序不能反）
        j = n
        while j > 0:
            i = back[j]
            if i + 1 == j and u[i] not in pieces:
                tmp = []
                voc._char(u[i], tmp)
                segs.append(tmp)
            else:
                segs.append([pieces[u[i:j]]])
            j = i
        c = tuple(x for seg in reversed(segs) for x in seg)
        if len(self._cache) < 2_000_000:
            self._cache[u] = c
        return c

    def encode(self, text):
        if self.global_dp:
            return self._encode_global(text)
        voc, out, enc = self.voc, [], self.voc._enc
        route = self._route
        append, extend = out.append, out.extend
        for u in voc.seg.cut(text):
            v = enc.get(u)
            if v.__class__ is int:
                append(v)
            else:
                extend(route(u))
        return out

    def _encode_global(self, text):
        """整段文本上的 DP（不依赖 jieba 单元边界；代价函数与 _route 相同）。"""
        n = len(text)
        if n == 0:
            return []
        S = self.voc.S
        pieces = self._pieces
        H, maxp, char_cost, rank_pen = self._H, self.max_piece, self.char_cost, self.rank_pen
        lp = self.len_pen
        ct = self._cost
        INF = float('inf')
        best = [INF] * (n + 1)
        back = [0] * (n + 1)
        best[0] = 0.0
        get = pieces.get
        pre = self._gpre                                       # 所有片的真前缀：没有片以 text[i:j] 为前缀时就不用再往长试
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
                    if ct is not None:
                        c = bi + ct[k] + rank_pen * k / H
                    else:
                        c = bi + 1.0 + rank_pen * k / H + (lp * (j - i - 1) if lp else 0.0)
                    if c < best[j]:
                        best[j] = c
                        back[j] = i
                if s not in pre:
                    break
                j += 1
            if text[i] not in pieces:                  # 头部单字永远比兜底的数位码（2–3 个 token）省；只有不在头部的字才走兜底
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
                self.voc._char(text[i], tmp)
                segs.append(tmp)
            else:
                segs.append([pieces[text[i:j]]])
            j = i
        return [x for seg in reversed(segs) for x in seg]

    def decode(self, ids):
        return self.voc.decode(ids)


def load(name):
    """name = 'exp:<profile>:<mode>'"""
    _, profile, mode = name.split(':', 2)
    path = os.path.join(C.ARTIFACTS, profile)
    voc = OpenASHVoc2(path)
    return ExpVoc(voc, mode, artifact_dir=path), voc


if __name__ == '__main__':
    # 自检：一段文本在原样 / sub 两种路线下的 token 数和切分
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    profile = sys.argv[1] if len(sys.argv) > 1 else 'u16_ml'
    path = os.path.join(C.ARTIFACTS, profile)
    base = OpenASHVoc2(path)
    exp = ExpVoc(base, 'sub')
    s = '林肯故居位于华盛顿西北区，绕太阳运转的近地小行星 2024 YR4 的轨道半长轴为 1.13 au。Hello wörld, def foo_bar(): return 0'

    def show(ids):
        return ' | '.join(repr(base._pieces[i]) if i < len(base._pieces) else '«code»' for i in ids)
    for nm, f in (('base', base.encode), ('sub', exp.encode)):
        ids = f(s)
        print('%-5s %3d ids | %.2f 字节/id | lossless %s' % (nm, len(ids), len(s.encode('utf-8')) / len(ids), base.decode(ids) == s))
    print('base:', show(base.encode(s)))
    print('sub :', show(exp.encode(s)))
