# -*- coding: utf-8 -*-
"""test_fast.py — C 扩展（openashvoc2._fast）与纯 Python 实现的逐 id 等价性检查。
没有编译扩展时整份测试跳过（编码自动走纯 Python，结果本来就相同）。

运行：  .venv\\Scripts\\python.exe tests\\test_fast.py
覆盖：
  A. 切分：成词 + 前导空格贴词 + 短语回并，C 与 Python 逐 token 相同（留出集样本 + 对抗串）
  B. 编码：ids 完全相同；解码：C 与 Python 输出相同（含越界 / 悬空 / 随机 id 序列、numpy 标量）
  C. 冷区查找：C 的二分 + 核对 与 Python 的 bisect + 解码核对 结果相同
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2 import segment as SEG  # noqa: E402
from openashvoc2 import tokenizer as TOK  # noqa: E402

ok = True


def check(name, cond, detail=''):
    global ok
    ok = ok and bool(cond)
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail), flush=True)


def py_group(raw, text, attach=True, wide=False):
    """纯 Python 的成词 + 贴空格。wide=True 用宽模式的字母表和 attachable（多语言版产物，meta.wide_letters）。"""
    if wide:
        out = SEG._group_letters(raw, SEG._WIDE_LETTERS)
        return SEG.attach_space(out, SEG.attachable_wide) if attach else out
    out = raw if SEG._LAT_SCAN.search(text) is None else SEG._group_letters(raw)
    return SEG.attach_space(out) if attach else out


def py_merge(trie, toks):
    out = []
    i, n = 0, len(toks)
    g = trie.get
    while i < n:
        t = toks[i]
        root = g(t)
        if root is None:
            out.append(t)
            i += 1
            continue
        best = None
        best_len = 1
        children = root[1]
        j = i + 1
        lim = i + (SEG.MAX_WS if t.isspace() else SEG.MAX_N)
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
            out.append(t)
            i += 1
        else:
            out.append(best)
            i += best_len
    return out


def adversarial():
    rng = random.Random(7)
    ws = [' ', '\t', '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\x1f', '\xa0', '\u2000', '\u2003', '\u2028', '\u2029', '\u3000', '\u205f']
    pool = list('the quick brown fox jumps 的 了 我们 可以 if return def  ,.;:()[]{}=+-/*"\'\n\t 中文字符éüñ中文アイウ가')
    pool = [c for c in pool] + ['abc', 'def', ' return', ' the', '  ', '\n\n', '    ', ' x)', '}\n', ')\n', ':\n', '。\n', '，我们', ' de', ' la', ' que']
    out = []
    for _ in range(1500):
        s = ''.join(rng.choice(pool) for _ in range(rng.randint(0, 60)))
        if rng.random() < 0.3:
            s += rng.choice(ws) * rng.randint(1, 10)
        if rng.random() < 0.15:
            cps = []
            while len(cps) < rng.randint(1, 12):
                cp = rng.randint(0, 0x10FFFF)
                if not (0xD800 <= cp <= 0xDFFF):
                    cps.append(cp)
            s = ''.join(map(chr, cps)) + s
        out.append(s)
    return out + ['', ' ', '   ', '\n', '\n\n\n', ' \xa0 ', '\u3000', '\u2003\u2003', 'a' * 5000, ' the the the', '\x1c\x1d', 'a\x1c b',
                  'Если х=1, то y=2.', 'İstanbul ışık', 'CAFÉ café', 'x' * 15 + ' ' + 'y' * 15,
                  # 宽模式（多语言版产物）：组合符号进词、假名 / 谚文成词并贴空格
                  'हिन्दी भारत की जनता', '한국어 텍스트입니다. 한국의 수도는', 'のテキストです。これは日本語のテキストで', 'ภาษาไทย ตัวอย่าง',
                  'مرحبا بكم في العالم', ' שלום עולם', 'αβγ δεζ ηθι', 'ab\u093fcd', 'क', ' क', '  क', 'cafe\u0301 bar', 'e\u0301\u0302 x',
                  '한글Englishmix한글', '日本語English語', 'ab한국어 cd', ' न', 'भारत', '\u093f', 'a\u0301', '\ud800한국어', '한\u0000국',
                  'テスト\\n\\n    インデント', 'क्\u200dष', 'เ\\u0e48', '  भारत  ', '\n    한국어']


def main():
    print('=' * 72)
    print('C 扩展与纯 Python 的等价性')
    print('=' * 72)
    if SEG._fast is None or TOK._fast is None:
        print('  SKIP：没有编译 openashvoc2._fast（scripts/build_fast.py），编码走纯 Python，无需比对')
        return 0
    print('  扩展：%s' % SEG._fast.__file__)
    fast = (SEG._fast, TOK._fast)
    rng = random.Random(3)
    for art in ('u16_ml', 'u16', 'v6400', 'v131072_xl', 'u16_noas'):
        path = os.path.join(C.ARTIFACTS, art)
        if not os.path.exists(os.path.join(path, 'tail.bin')):
            continue
        v = TOK.OpenASHVoc2(path)
        docs = []
        for s in C.eval_sets():
            docs += C.read_docs(C.eval_path(s))[:12]
        docs += adversarial()
        bad_cut = bad_ids = 0
        for d in docs:
            try:
                raw = v.seg._engine().cut(d, v.seg.hmm)
            except UnicodeEncodeError:               # 孤立代理字符：与 Segmenter.cut 相同的逐段回退
                raw = v.seg._cut_surrogates(d)
            SEG._fast = None
            TOK._fast = None
            ref_units = py_merge(v.seg._trie, py_group(raw, d, v.seg.attach, v.seg.wide))
            ref_ids = TOK.OpenASHVoc2._encode_py(v, ref_units)
            SEG._fast, TOK._fast = fast
            if v.seg.cut(d) != ref_units:
                bad_cut += 1
            if v.encode(d) != ref_ids:
                bad_ids += 1
        check('%s 切分逐 token 相同' % art, bad_cut == 0, '%d/%d 不一致' % (bad_cut, len(docs)))
        check('%s 编码逐 id 相同' % art, bad_ids == 0, '%d/%d 不一致' % (bad_ids, len(docs)))

        # 解码：真实 id + 对抗 id 序列
        V, N = v.vocab_size, v.N
        seqs = [v.encode(d) for d in docs[:200]]
        seqs += [[-1, 10 ** 9, 1], [v.ts_b, v.ts_b, v.S, v.rs_b, v.rc_b, v.re_b], [], [V - 1, 0], [v.ts_b, v.te_b],
                 [v.rs_b, v.rc_b + v.b - 1, v.re_b + v.b - 1], [v.ts_b + v.a - 1, v.te_b + v.a - 1]]
        seqs += [[rng.randint(-5, V + 5) for _ in range(rng.randint(0, 30))] for _ in range(300)]
        try:
            import numpy as np
            dt = np.uint16 if V <= 65536 else np.uint32
            seqs.append([dt(x) for x in v.encode(docs[0])])
        except ImportError:
            pass
        bad_dec = 0
        for ids in seqs:
            a = v.decode(ids)
            TOK._fast = None
            b = TOK.OpenASHVoc2.decode(v, ids)
            TOK._fast = fast[1]
            if a != b:
                bad_dec += 1
        check('%s 解码与 Python 相同' % art, bad_dec == 0, '%d/%d 不一致' % (bad_dec, len(seqs)))

        # 冷区查找
        import bisect
        from openashvoc2.tokenizer import h64
        units = set()
        for d in docs[:300]:
            for u in v.seg.cut(d):
                units.add(u)
        bad_cold = 0
        for u in list(units)[:20000]:
            h = h64(u)
            hs = v._hashes
            i = bisect.bisect_left(hs, h)
            ref = -1
            if i < len(hs) and hs[i] == h and v.piece(v._hidx[i]) == u:
                ref = v._hidx[i]
            if int(fast[1].cold_lookup(h, u, v._hashes, v._hidx, v._off, v._tailb)) != int(ref):
                bad_cold += 1
        check('%s 冷区查找与 Python 相同' % art, bad_cold == 0, '%d/%d 不一致' % (bad_cold, min(20000, len(units))))

    # 速度抽检（只是提示，不作断言）
    v = TOK.OpenASHVoc2(os.path.join(C.ARTIFACTS, 'u16_ml'))
    text = ''.join(C.read_docs(C.eval_path('zh_ufw'))[:60])
    v.encode(text[:20000])
    t0 = time.perf_counter()
    ids = v.encode(text)
    t_fast = time.perf_counter() - t0
    SEG._fast = None
    TOK._fast = None
    t0 = time.perf_counter()
    assert v.encode(text) == ids
    t_py = time.perf_counter() - t0
    SEG._fast, TOK._fast = fast
    print('  速度抽检（zh_ufw %.0f 万字符）：C %.2f M 字/s，Python %.2f M 字/s（%.1fx）' % (
        len(text) / 1e4, len(text) / t_fast / 1e6, len(text) / t_py / 1e6, t_py / t_fast))
    print('\n%s' % ('全部通过 ✔' if ok else '存在失败项 ✘'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
