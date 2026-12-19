# -*- coding: utf-8 -*-
"""fuzz_roundtrip.py — 随机/对抗输入的无损回灌模糊测试（真实产物）。

生成：随机码点串（含增补平面、组合字符、控制字符、私用区）、随机 ASCII/连接符/空白串、
真实留出集文档的随机切片拼接。断言 decode(encode(x)) == x 且所有 id 在 [0, vocab_size)。
运行：  .venv\\Scripts\\python.exe tests\\fuzz_roundtrip.py [artifact=u16] [n=20000] [seed=1]
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402


def rand_unicode(rng, n):
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.45:
            cp = rng.randint(0x4E00, 0x9FFF)
        elif r < 0.60:
            cp = rng.randint(32, 126)
        elif r < 0.70:
            cp = rng.choice([0x3000, 0x3001, 0x3002, 0xFF0C, 0xFF01, 0x2014, 0x2026, 0x00B7, 0x02CA, 0x0301, 0x0E01, 0x0627, 0x0410])
        elif r < 0.80:
            cp = rng.randint(0x10000, 0x10FFFF)
        elif r < 0.88:
            cp = rng.randint(0xE000, 0xF8FF)
        elif r < 0.94:
            cp = rng.randint(0, 31)
        else:
            cp = rng.randint(0, 0x10FFFF)
        if 0xD800 <= cp <= 0xDFFF:
            cp = 0x20
        out.append(chr(cp))
    return ''.join(out)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'u16'
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rng = random.Random(seed)
    voc = OpenASHVoc2(os.path.join(C.ARTIFACTS, name))
    V = voc.vocab_size
    pool = []
    for s in C.eval_sets():
        pool += C.read_docs(C.eval_path(s))[:60]
    bad = 0
    total_chars = total_ids = 0
    for i in range(n):
        r = rng.random()
        if r < 0.35:
            t = rand_unicode(rng, rng.randint(0, 60))
        elif r < 0.55:
            t = ''.join(rng.choice('abcXYZ019._-+#&% \t\n\r') for _ in range(rng.randint(0, 80)))
        elif r < 0.70:
            t = ''.join(rng.choice('    \t\n\r\x0b\x0c\x00\x1f\x7f') for _ in range(rng.randint(0, 40)))
        elif r < 0.95:
            d = rng.choice(pool)
            a = rng.randint(0, max(0, len(d) - 1))
            b = min(len(d), a + rng.randint(0, 300))
            t = d[a:b]
        else:
            t = rand_unicode(rng, rng.randint(0, 5)) + rng.choice(pool)[:40] + ''.join(rng.choice(' \n\t.,') for _ in range(5))
        ids = voc.encode(t)
        total_chars += len(t)
        total_ids += len(ids)
        ok = all(0 <= x < V for x in ids) and voc.decode(ids) == t
        dec = voc.decoder()
        ok = ok and ''.join(dec.push(x) for x in ids) + dec.flush() == t
        if not ok:
            bad += 1
            if bad <= 5:
                print('FAIL', repr(t[:80]), ids[:20])
    print('%s: %d cases, fail %d, %d chars / %d ids' % (name, n, bad, total_chars, total_ids))
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
