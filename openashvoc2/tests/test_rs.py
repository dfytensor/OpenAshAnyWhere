# -*- coding: utf-8 -*-
"""test_rs.py — Rust 单趟编码器（openashvoc2._rs）与现有路径的逐 id 等价性检查。
没有编译扩展时整份测试跳过（编码自动走 C 扩展 / 纯 Python，结果本来就相同）。

运行：  .venv\\Scripts\\python.exe tests\\test_rs.py
覆盖：
  A. 留出集全部 12 个集的文档 + 对抗串 + 随机 Unicode 串：Rust 的 ids 与「C 路径」「纯 Python 路径」都完全相同
  B. 未命中路线：冷区 / 子词 / 按字符兜底的单元第一次走 Python 的 _slow，第二次走 Rust 缓存，结果相同
  C. 孤立代理字符回退、空串、encode_u32、pickle 往返、多线程并发编码
"""
import os
import pickle
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2 import segment as SEG  # noqa: E402
from openashvoc2 import tokenizer as TOK  # noqa: E402
from test_fast import adversarial, py_group, py_merge  # noqa: E402

ok = True


def check(name, cond, detail=''):
    global ok
    ok = ok and bool(cond)
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail), flush=True)


def ref_ids(v, d):
    """纯 Python 参考：rjieba → 成词 / 贴空格 → 回并 → 映射，全部是 Python 循环。"""
    raw = v.seg._engine().cut(d, v.seg.hmm)
    return TOK.OpenASHVoc2._encode_py(v, py_merge(v.seg._trie, py_group(raw, d, v.seg.attach, v.seg.wide)))


def main():
    print('=' * 72)
    print('Rust 单趟编码器与现有路径的等价性')
    print('=' * 72)
    if TOK._rs is None:
        print('  SKIP：没有编译 openashvoc2._rs（scripts/build_rs.py），无需比对')
        return 0
    print('  扩展：%s' % TOK._rs.__file__)
    rng = random.Random(11)
    fuzz = []
    for _ in range(3000):
        cps = []
        while len(cps) < rng.randint(0, 40):
            cp = rng.choice([rng.randint(0x20, 0x7E), rng.randint(0x80, 0x7FF), rng.randint(0x800, 0xFFFF),
                             rng.randint(0x10000, 0x10FFFF), rng.randint(0x2E80, 0x9FFF), rng.randint(0xAC00, 0xD7A3)])
            if not (0xD800 <= cp <= 0xDFFF):
                cps.append(cp)
        fuzz.append(''.join(map(chr, cps)))
    for art in ('u16_ml', 'v131072_ml', 'u16', 'v6400', 'legacy23k', 'u16_noas', 'v131072_xl', 'v262144_xl'):
        path = os.path.join(C.ARTIFACTS, art)
        if not os.path.exists(os.path.join(path, 'tail.bin')):
            continue
        v = TOK.OpenASHVoc2(path)
        rs = v._rs
        v._rs = None
        docs = []
        for s in C.eval_sets():
            docs += C.read_docs(C.eval_path(s))[:40]
        docs += adversarial() + fuzz
        bad_c = bad_py = n_mis = 0
        first = {}
        for d in docs:
            try:
                r = rs.encode(d, v._slow)
            except UnicodeEncodeError:       # 孤立代理字符：Rust 侧拒绝，encode() 应回退
                r = v.encode(d)
            c = v.encode(d)
            if r != c:
                bad_c += 1
                if bad_c <= 3:
                    print('     C 路径不一致: %r\n       rs=%s\n       c =%s' % (d[:80], r[:12], c[:12]))
        check('%s 与 C 路径逐 id 相同' % art, bad_c == 0, '%d/%d 不一致' % (bad_c, len(docs)))
        for d in docs[::7]:
            if rs.encode(d, v._slow) != ref_ids(v, d):
                bad_py += 1
        check('%s 与纯 Python 逐 id 相同' % art, bad_py == 0, '%d/%d 不一致' % (bad_py, len(docs[::7])))

        # B. 未命中路线：统计 _slow 被调用的次数（第一次出现）与缓存命中（第二次出现）
        calls = [0]
        slow0 = v._slow

        def slow_count(t, ids):
            calls[0] += 1
            slow0(t, ids)
        v._rs = v._build_rs()
        v._slow = slow_count
        a = v.encode(docs[0])
        n1 = calls[0]
        calls[0] = 0
        b = v.encode(docs[0])
        n2 = calls[0]
        calls[0] = 0
        c2 = v.encode(docs[0] + '\n' + docs[1])
        n3 = calls[0]
        v._slow = slow0
        check('%s 未命中单元只交给 Python 一次' % art, a == b and n2 == 0, '首次 _slow %d 次，第二次 %d 次' % (n1, n2))
        check('%s 缓存跨文本有效' % art, n3 <= len(set(v.seg.cut(docs[1]))) + 4 and v.decode(c2) == docs[0] + '\n' + docs[1],
              '拼接两篇时新的 _slow %d 次（第二篇 %d 个不同单元）' % (n3, len(set(v.seg.cut(docs[1])))))
        v._rs = rs

        # C. 空串 / encode_u32 / 代理字符回退 / pickle
        check('%s 空串与 encode_u32' % art, v.encode('') == [] and list(TOK.array('I', v.encode_u32(docs[2]))) == v.encode(docs[2]))
        sur = 'ab\ud800中' + docs[3][:50] + '\udfff'
        check('%s 孤立代理字符回退' % art, v.encode(sur) == TOK.OpenASHVoc2._encode_py(v, py_merge(v.seg._trie, py_group(v.seg._cut_surrogates(sur), sur, v.seg.attach, v.seg.wide))))
        v2 = pickle.loads(pickle.dumps(v))
        check('%s pickle 往返后仍走 Rust 且结果相同' % art, v2._rs is not None and v2.encode(docs[4]) == v.encode(docs[4]))
    # 多线程：同一个编码器 8 线程并发，结果与串行相同
    v = TOK.OpenASHVoc2(os.path.join(C.ARTIFACTS, 'u16_ml'))
    texts = [d for s in C.eval_sets() for d in C.read_docs(C.eval_path(s))[:15]]
    want = [v.encode(t) for t in texts]
    got = [None] * len(texts)

    def work(i0, step):
        for i in range(i0, len(texts), step):
            got[i] = v.encode(texts[i])
    ths = [threading.Thread(target=work, args=(k, 8)) for k in range(8)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    check('8 线程并发编码结果相同', got == want)
    st = v._rs.stats()
    print('  u16_ml Rust 表：单元 %d 个，回并 token %d 个，短语节点 %d 个，未命中缓存 %d 个' % st)

    # 速度抽检（只是提示，不作断言）
    for name in ('zh_ufw', 'en_ufw', 'code_repo'):
        text = ''.join(C.read_docs(C.eval_path(name))[:80])
        v.encode(text[:5000])
        t0 = time.perf_counter()
        ids = v.encode(text)
        t_rs = time.perf_counter() - t0
        v._rs = None
        t0 = time.perf_counter()
        assert v.encode(text) == ids
        t_c = time.perf_counter() - t0
        v._rs = v._build_rs()
        print('  速度抽检（%s %.0f 万字符）：Rust %.2f M 字/s，C 扩展 %.2f M 字/s（%.1fx）' % (
            name, len(text) / 1e4, len(text) / t_rs / 1e6, len(text) / t_c / 1e6, t_c / t_rs))
    print('\n%s' % ('全部通过 ✔' if ok else '存在失败项 ✘'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
