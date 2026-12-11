# -*- coding: utf-8 -*-
"""add_dyvar_maps.py — 给一个新的 dy 系变体登记 bench 映射（通用；没有链在跑的时候才能用——改的是已跟踪的文件）。
    用法：python add_dyvar_maps.py --key full_v53dyX_80k --arch v53dyX [--check]
    ① bench_longrange.py 的 ARCH_MAP：登记在 dyi 那一条之后。没登记的 full_v53d* 键会被 loader 明确拒绝（REFUSING）。
    ② probe_pos2048.py 的 ARCH_OF：没登记会 KeyError（dyR 的链就是在这一张表上失败的）。
    已经登记过时什么都不做。每处替换都核对出现次数；ARCH_MAP 是「第一个前缀命中者胜」，这里顺带核对新键不会被更靠前的条目抢走。
    换行符保持原样。--check 只核对不写。"""
import re
import sys

R = 'F:/OpenASH2605/'
args = sys.argv[1:]


def arg(name):
    return args[args.index(name) + 1] if name in args and len(args) > args.index(name) + 1 else None


KEY, ARCH = arg('--key'), arg('--arch')
assert KEY and ARCH and re.fullmatch(r'[A-Za-z0-9_]+', KEY) and re.fullmatch(r'[A-Za-z0-9_]+', ARCH), \
    'usage: add_dyvar_maps.py --key <checkpoint key> --arch <arch> [--check]'
out = {}


def load(name):
    raw = open(R + name, encoding='utf-8', newline='').read()
    return raw.replace('\r\n', '\n'), ('\r\n' if '\r\n' in raw else '\n')


# ---- bench_longrange.py ----
s, nl = load('bench_longrange.py')
if "('%s', '%s')" % (KEY, ARCH) in s:
    print('bench_longrange.py: already registered')
else:
    anchor = "                     ('full_v53dyi_80k', 'v53dyi'),\n"
    assert s.count(anchor) == 1, 'bench-map anchor not found exactly once'
    i0 = s.index('ARCH_MAP = [')
    block = s[i0:s.index('arch = None', i0)]
    am = re.findall(r"\('([A-Za-z0-9_]+)', '([A-Za-z0-9_]+)'\)", block)
    hit = next(((pre, a) for pre, a in am if KEY.startswith(pre)), None)
    assert hit is None, 'bench-map: an earlier ARCH_MAP entry would capture %s first: %r' % (KEY, hit)
    s = s.replace(anchor, anchor + "                     ('%s', '%s'),\n" % (KEY, ARCH))
    compile(s, 'bench_longrange.py', 'exec')
    out['bench_longrange.py'] = s.replace('\n', nl)

# ---- probe_pos2048.py ----
s, nl = load('probe_pos2048.py')
if "'%s': '%s'" % (KEY, ARCH) in s:
    print('probe_pos2048.py: already registered')
else:
    line_start = s[:s.index("'full_v53dyi_80k': 'v53dyi'")].rfind('\n') + 1
    line_end = s.index('\n', s.index("'full_v53dyi_80k': 'v53dyi'"))
    indent = s[line_start:s.index("'full_v53dyi_80k': 'v53dyi'")]
    old = s[line_start:line_end]
    assert old.rstrip().endswith(','), 'pos-map anchor line does not end with a comma: %r' % old
    s = s[:line_end] + "\n%s'%s': '%s'," % (indent, KEY, ARCH) + s[line_end:]
    compile(s, 'probe_pos2048.py', 'exec')
    out['probe_pos2048.py'] = s.replace('\n', nl)

if not out:
    print('nothing to do (both tables already have %s)' % KEY)
    sys.exit(0)
if '--check' in args:
    print('check only: would register %s -> %s in %s; nothing written' % (KEY, ARCH, ', '.join(out)))
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('patched', k, len(v.splitlines()), 'lines')
