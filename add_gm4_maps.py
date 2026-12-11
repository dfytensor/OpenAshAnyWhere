# -*- coding: utf-8 -*-
"""add_gm4_maps.py — 一次性补丁（跑一次；dyi 的链结束后才跑——改的是已跟踪的文件）：把 GM-4 的 checkpoint 键 full_gdnm4_160k 登记进两张映射表。
    ① bench_longrange.py 的 ARCH_MAP：必须登记，而且必须排在 full_gdn 前缀分支之前——没有登记的 full_gdnm4_160k 不会报错，
       会被前缀分支当成纯 GDN 基线加载（静默出错）。
    ② probe_pos2048.py 的 ARCH_OF：没有登记会 KeyError（dyR 的链就是在这一张表上失败的）。
    每处替换都核对出现次数，对不上就中止、不写任何文件；--check 只核对不写。换行符保持原样。"""
import re
import sys

R = 'F:/OpenASH2605/'
args = sys.argv[1:]
out, fail = {}, []


def rep(s, old, new, n, tag):
    c = s.count(old)
    if c != n:
        fail.append('%s: expected %d, found %d for %r' % (tag, n, c, old[:70]))
        return s
    return s.replace(old, new)


def load(name):
    raw = open(R + name, encoding='utf-8', newline='').read()
    return raw.replace('\r\n', '\n'), ('\r\n' if '\r\n' in raw else '\n')


NOTE = 'GM-4（2026-12-11）：gdnm3 + MEM 键里身份段的能量占比 0.35（arch gdnm4），160k'

s, nl = load('bench_longrange.py')
s = rep(s, "                     ('full_gdnm3_s2_160k', 'gdnm3'),\n",
        "                     ('full_gdnm3_s2_160k', 'gdnm3'),\n"
        "                     # %s。同样必须排在下面的 full_gdn 前缀分支之前（没登记的键会被当成纯 GDN 加载）\n"
        "                     ('full_gdnm4_160k', 'gdnm4'),\n" % NOTE, 1, 'bench-map')
assert s.count("('full_gdnm4_160k', 'gdnm4')") == 1, 'bench-map: full_gdnm4_160k must appear exactly once in ARCH_MAP'
i_new = s.index("('full_gdnm4_160k', 'gdnm4')")
# ARCH_MAP 是「第一个前缀命中者胜」：新键之前不得有别的条目是它的前缀，否则会先被抢走
earlier = [(m.group(1), m.group(2)) for m in re.finditer(r"\('([A-Za-z0-9_]+)', '([A-Za-z0-9_]+)'\)", s[:i_new])]
hit = [(p, a) for p, a in earlier if 'full_gdnm4_160k'.startswith(p)]
assert not hit, 'bench-map: an earlier ARCH_MAP entry would capture full_gdnm4_160k first: %r' % hit
assert i_new < s.index("key.startswith('full_gdn')"), 'bench-map: the entry must come before the full_gdn prefix branch'
if not fail:
    compile(s, 'bench_longrange.py', 'exec')
    out['bench_longrange.py'] = s.replace('\n', nl)

s, nl = load('probe_pos2048.py')
old = "'full_gdnm_160k': 'gdnm', 'full_gdnm2_160k': 'gdnm2', 'full_gdnm3_160k': 'gdnm3'}"
line_start = s[:s.index(old)].rfind('\n') + 1
indent = s[line_start:s.index(old)]
s = rep(s, old,
        "'full_gdnm_160k': 'gdnm', 'full_gdnm2_160k': 'gdnm2', 'full_gdnm3_160k': 'gdnm3',\n"
        "%s# %s\n"
        "%s'full_gdnm4_160k': 'gdnm4'}" % (indent, NOTE, indent), 1, 'pos-map')
if not fail:
    compile(s, 'probe_pos2048.py', 'exec')
    out['probe_pos2048.py'] = s.replace('\n', nl)

if fail:
    print('FAILED (nothing written):')
    for f in fail:
        print('  ', f)
    sys.exit(1)
if '--check' in args:
    print('check only: both mapping entries would be inserted; nothing written')
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('patched', k, len(v.splitlines()), 'lines')
