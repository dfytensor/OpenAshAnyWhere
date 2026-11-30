# -*- coding: utf-8 -*-
"""patch_dm_heads.py — 给 open_ash_v3.py 的 dm_heads 参数补完剩余传递链（幂等；每处断言恰好命中一次；ast.parse 通过才写盘）
已完成（手工）：MaxStateSuper 签名加 dm_heads=4；gam 初值表改为可循环。
本脚本补：self.dm_heads 赋值、DecoderLayer 签名与向 MaxStateSuper 的传递、OpenASH_V3 签名与向 DecoderLayer 的传递。
"""
import ast
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
P = r'F:\OpenASH2605\open_ash_v3.py'
src = open(P, encoding='utf-8', newline='').read()
NL = '\r\n' if '\r\n' in src else '\n'
print('line ending:', repr(NL))


def sub(pattern, repl, text, name):
    n = len(re.findall(pattern, text))
    assert n == 1, '%s: expected exactly 1 match, found %d' % (name, n)
    return re.sub(pattern, repl, text, count=1)


if 'self.dm_heads = dm_heads' not in src:
    src = sub(r'self\.dm_heads = 4(\s*\n)', 'self.dm_heads = dm_heads   # dm_heads 可配置（2026-11-30）；默认 4，与此前全部 checkpoint 逐位一致' + r'\1', src, 'B assign')
else:
    print('B already patched')
if re.search(r'dm_qnorm=False, dm_heads=4\):\s*\n\s*super\(DecoderLayer', src):
    print('D already patched')
else:
    src = sub(r'dm_qnorm=False\):(\s*\n\s*super\(DecoderLayer, self\)\.__init__\(\))', r'dm_qnorm=False, dm_heads=4):\1', src, 'D DecoderLayer signature')
if re.search(r'dm_qnorm=dm_qnorm, dm_heads=dm_heads\)\s*\n\s*if em_ref is not None', src):
    print('E already patched')
else:
    src = sub(r'dm_qnorm=dm_qnorm\)(\s*\n\s*if em_ref is not None:)', r'dm_qnorm=dm_qnorm, dm_heads=dm_heads)\1', src, 'E DecoderLayer->MaxStateSuper')
if re.search(r'dm_qnorm=False, dm_heads=4\):\s*\n\s*super\(OpenASH_V3', src):
    print('F already patched')
else:
    src = sub(r'dm_qnorm=False\):(\s*\n\s*super\(OpenASH_V3, self\)\.__init__\(\))', r'dm_qnorm=False, dm_heads=4):\1', src, 'F OpenASH_V3 signature')
if re.search(r'dm_qnorm=dm_qnorm, dm_heads=dm_heads\)\s*\n\s*for i in range\(num_layers\)', src):
    print('G already patched')
else:
    src = sub(r'dm_qnorm=dm_qnorm\)(\s*\n\s*for i in range\(num_layers\)\]\))', r'dm_qnorm=dm_qnorm, dm_heads=dm_heads)\1', src, 'G OpenASH_V3->DecoderLayer')

ast.parse(src)
open(P, 'w', encoding='utf-8', newline='').write(src)
print('patched and parsed OK')
for i, ln in enumerate(src.split(NL), 1):
    if 'dm_heads' in ln and ('dm_heads=4' in ln or 'dm_heads=dm_heads' in ln or 'self.dm_heads = dm_heads' in ln):
        print('  L%d: %s' % (i, ln.strip()[:110]))
