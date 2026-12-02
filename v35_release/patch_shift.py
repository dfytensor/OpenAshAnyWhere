# -*- coding: utf-8 -*-
"""patch_shift.py — 加入"移位写入"两个开关（默认关闭；关闭时与现有代码逐位一致）
  dm_shift：侧记忆用前一位置的键写当前 token 的值  (k_{t-1} → v_t)
  kv_shift：主记忆的 MEM 永久头用前一位置的键写当前 token 的值（其余头不变）
动机：现有两个记忆写的都是"位置 t 的键 → 位置 t 的值"。要预测下一个 token，查询必须去匹配下一位置的键，
     而那个键里含有下一个 token 自己的身份，匹配天生模糊。移位写入存的是"以上下文结尾的键 → 下一个 token 的值"，
     查询与键来自同一个上下文，匹配精确——这是复制召回（归纳）所需的转移记忆。
每处断言恰好命中一次；ast.parse 通过才写盘；线程化用容忍空白的正则。
"""
import ast
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
P = r'F:\OpenASH2605\open_ash_v3.py'
src = open(P, encoding='utf-8', newline='').read()
NL = '\r\n' if '\r\n' in src else '\n'


def sub(pattern, repl, text, name, count=1):
    n = len(re.findall(pattern, text))
    assert n == count, '%s: expected %d match(es), found %d' % (name, count, n)
    return re.sub(pattern, repl, text)


if 'dm_shift=False, kv_shift=False' in src:
    print('already patched')
    sys.exit(0)

# a/b/c 三个签名
src = sub(r'dm_qnorm=False, dm_heads=4\):(\s*\n\s*super\(MaxStateSuper, self\)\.__init__\(\))',
          r'dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False):\1', src, 'a MaxStateSuper signature')
src = sub(r'dm_qnorm=False, dm_heads=4\):(\s*\n\s*super\(DecoderLayer, self\)\.__init__\(\))',
          r'dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False):\1', src, 'b DecoderLayer signature')
src = sub(r'dm_qnorm=False, dm_heads=4\):(\s*\n\s*super\(OpenASH_V3, self\)\.__init__\(\))',
          r'dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False):\1', src, 'c OpenASH_V3 signature')
# d 两处调用透传（DecoderLayer→MaxStateSuper 与 OpenASH_V3→DecoderLayer 的调用文本相同）
src = sub(r'dm_qnorm=dm_qnorm, dm_heads=dm_heads\)', r'dm_qnorm=dm_qnorm, dm_heads=dm_heads, dm_shift=dm_shift, kv_shift=kv_shift)',
          src, 'd call sites', count=2)
# e 属性
src = sub(r'(\n(\s*)self\.dm_state = dm_state\s*\n)',
          lambda m: m.group(1) + m.group(2) + '# v5.3 移位写入开关（默认关闭）：dm_shift=侧记忆、kv_shift=主记忆 MEM 头\n'
                    + m.group(2) + 'self.dm_shift = bool(dm_shift) and bool(dm_state)\n'
                    + m.group(2) + 'self.kv_shift = bool(kv_shift)\n', src, 'e attributes')
# f 侧记忆：键沿序列右移一位（位置 0 用自身键，避免零键）
src = sub(r'(\n(\s*)d_k = \(d_k / \(d_k\.norm\(dim=-1, keepdim=True\) \+ 1e-6\)\)\.to\(torch\.bfloat16\)\s*\n)',
          lambda m: m.group(1) + m.group(2) + 'if self.dm_shift:\n'
                    + m.group(2) + '    # v5.3DSK: 移位写入——用前一位置的键写当前 token 的值（上下文 → 下一 token 的转移记忆）\n'
                    + m.group(2) + '    d_k = torch.cat([d_k[:, :1], d_k[:, :-1]], dim=1)\n', src, 'f side-memory shift')
# g 主记忆 MEM 头移位（β 与值仍取当前位置；只改送入核的键）
anchor = r'(\n(\s*)beta_f = torch\.cat\(\[torch\.ones_like\(beta_f\[\.\.\., :mh\]\), beta_f\[\.\.\., mh:\]\], dim=-1\)\s*\n)'
src = sub(anchor, lambda m: m.group(1)
          + m.group(2) + 'if self.kv_shift:\n'
          + m.group(2) + '    # v5.3DMK: MEM 永久头移位写入——前一位置的键 → 当前 token 的值；其余头与非 MEM 路径不变\n'
          + m.group(2) + '    k_shift = torch.cat([kk_f[:, :1, :mh], kk_f[:, :-1, :mh]], dim=1)\n'
          + m.group(2) + '    kk_f = torch.cat([k_shift, kk_f[:, :, mh:]], dim=2)\n', src, 'g main-memory MEM shift')

ast.parse(src)
open(P, 'w', encoding='utf-8', newline='').write(src)
print('patched and parsed OK')
for i, ln in enumerate(src.split(NL), 1):
    if 'dm_shift' in ln or 'kv_shift' in ln:
        print('  L%d: %s' % (i, ln.strip()[:120]))
