# -*- coding: utf-8 -*-
"""compare_example.py — 同一段文本在 初代 / OpenASHVoc2 / BPE 下的切分对比（给文档做样例）。

用法：  .venv\\Scripts\\python.exe scripts\\compare_example.py --artifact u16
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
EXAMPLES = [
    ('中文网页', '人工智能技术已经越来越快，包括深度学习、机器学习、自然语言处理、计算机视觉等。与此同时，也带来了伦理、隐私等方面的问题。'),
    ('中文指令', '好的，当然可以。根据您提供的产品描述，我们可以考虑以下几个方面：'),
    ('中英混排', 'RWKV 模型的推理显存占用比同规模 Transformer 低很多，尤其是长序列 (context length ≥ 8192) 的时候。'),
    ('英文', 'The quick brown fox jumps over the lazy dog. This is a classic sentence used in typing classes.'),
    ('代码', 'def binary_search(arr, x):\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = (low + high) // 2\n'),
]


def bpe_pieces(enc, text):
    return [enc.decode_single_token_bytes(t).decode('utf-8', 'replace') for t in enc.encode(text)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact', default='u16')
    ap.add_argument('--skip-legacy', action='store_true')
    ap.add_argument('--out', default='', help='把结果写到这个 UTF-8 文件（避免控制台编码问题）')
    a = ap.parse_args()
    if a.out:
        sys.stdout = open(a.out, 'w', encoding='utf-8')
    voc = OpenASHVoc2(os.path.join(C.ARTIFACTS, a.artifact))
    import tiktoken
    cl = tiktoken.get_encoding('cl100k_base')
    o2 = tiktoken.get_encoding('o200k_base')
    legacy = None
    if not a.skip_legacy:
        sys.path.insert(0, C.REPO)
        from open_ash_voc import OpenASHVoc
        legacy = OpenASHVoc(agent_voc_path=C.LEGACY_AGENT)
    for name, text in EXAMPLES:
        ids = voc.encode(text)
        units = voc.seg.cut(text)
        print('### %s' % name)
        print('`%s`' % text.replace('\n', '⏎'))
        print('字符 %d | 字节 %d | token 数：OpenASHVoc2 %d（%.2f 字/token）| cl100k %d | o200k %d%s' % (
            len(text), len(text.encode('utf-8')), len(ids), len(text) / len(ids), len(cl.encode(text)), len(o2.encode(text)),
            '' if legacy is None else ' | 初代 %d（%.2f 字/token）' % (len(legacy.encode(text)), len(text) / len(legacy.encode(text)))))
        print('OpenASHVoc2 单元：' + ' | '.join(u.replace('\n', '⏎') for u in units))
        print('cl100k：' + ' | '.join(p.replace('\n', '⏎') for p in bpe_pieces(cl, text)))
        print()


if __name__ == '__main__':
    main()
