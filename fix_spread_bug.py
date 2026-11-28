# -*- coding: utf-8 -*-
"""fix_spread_bug.py — 修复 kv_loga 初始化控制流 + 注册表如实化 + 新增 v53dme_ns / v53dn（幂等）

1) 模型：else 接错了 if（2026-11-22 的 kv_decay_grad 补丁引入）→ 改为互斥链
       if kv_decay_grad: 深度分级   elif kv_decay_spread: 逐头散布   else: 常数
2) 注册表如实化（保持已有 checkpoint 的训练配方可复现）：
   - dms / dml / dmq / dmh：全部 run 在 bug 之后训练（统一初值）→ 显式不传 kv_decay_spread
   - dme：dme@40k 在 bug 之前（散布）→ 保留；新增 v53dme_ns（统一初值，复现 dme@80k / dme_t1024）
3) 新增 v53dn：dms 的真实配方 + mem_heads=0（MEM 永久头消融）
4) 自检：全新构建各变体，打印 kv_loga 与 mem_heads
在 WSL venv 中运行；先 ast.parse 再写盘。"""
import ast
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
NL = chr(10)
ROOT = '/mnt/f/OpenASH2605'

# ---------- 1) 模型代码 ----------
P = ROOT + '/open_ash_v3.py'
src = open(P, encoding='utf-8').read()
if '            elif kv_decay_spread:' in src:
    print('open_ash_v3.py: control flow already fixed')
else:
    old = (
        "            if kv_decay_spread:" + NL +
        "                # v5.3DM: 逐头多尺度衰减初始化——γ 对数均匀散布 [γ_lo, γ_hi]；" + NL +
        "                #        kv_loga_h = softplus_inv(-log γ_h) = log(expm1(-log γ_h))（正域公式）" + NL +
        "                g_hi = -math.log(kv_decay_spread_hi)" + NL +
        "                g_lo = -math.log(kv_decay_spread_lo)" + NL +
        "                self.kv_loga = nn.Parameter(" + NL +
        "                    torch.log(torch.expm1(torch.linspace(g_hi, g_lo, heads))))" + NL +
        "            if kv_decay_grad:" + NL)
    assert src.count(old) == 1, 'model anchor count=%d' % src.count(old)
    new = (
        "            # 三者互斥：深度分级先验 > 逐头散布 > 常数。" + NL +
        "            # 修复（2026-11-28）：2026-11-22 的 kv_decay_grad 补丁把 else 接到了 if kv_decay_grad 上，" + NL +
        "            #   导致 kv_decay_spread=True 且未开 decay_grad 的变体，其散布初始化被常数初始化静默覆盖。" + NL +
        "            if kv_decay_grad:" + NL)
    src = src.replace(old, new, 1)
    old2 = (
        "                self.kv_loga = nn.Parameter(torch.log(torch.expm1(g_center * fac)))" + NL +
        "            else:" + NL +
        "                self.kv_loga = nn.Parameter(torch.full((heads,), theta0))" + NL)
    assert src.count(old2) == 1, 'model anchor2 count=%d' % src.count(old2)
    new2 = (
        "                self.kv_loga = nn.Parameter(torch.log(torch.expm1(g_center * fac)))" + NL +
        "            elif kv_decay_spread:" + NL +
        "                # v5.3DM: 逐头多尺度衰减初始化——γ 对数均匀散布 [γ_lo, γ_hi]；" + NL +
        "                #        kv_loga_h = softplus_inv(-log γ_h) = log(expm1(-log γ_h))（正域公式）" + NL +
        "                g_hi = -math.log(kv_decay_spread_hi)" + NL +
        "                g_lo = -math.log(kv_decay_spread_lo)" + NL +
        "                self.kv_loga = nn.Parameter(" + NL +
        "                    torch.log(torch.expm1(torch.linspace(g_hi, g_lo, heads))))" + NL +
        "            else:" + NL +
        "                self.kv_loga = nn.Parameter(torch.full((heads,), theta0))" + NL)
    src = src.replace(old2, new2, 1)
    ast.parse(src)
    open(P, 'w', encoding='utf-8', newline='').write(src)
    print('open_ash_v3.py: control flow fixed (parsed OK before write)')


# ---------- 2)+3) 注册表 ----------
def arch_block(s, arch):
    a = s.index("    if arch == '%s':" % arch)
    b = s.index("    if arch == '", a + 10)
    return a, b, s[a:b]


def drop_spread(block):
    """去掉块里的 kv_decay_spread 两个参数（块中间带逗号或块尾带右括号两种形态）"""
    mid = ("                          dm_state=True, kv_decay_spread=True," + NL +
           "                          kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999,")
    end = ("                          dm_state=True, kv_decay_spread=True," + NL +
           "                          kv_decay_spread_lo=0.90, kv_decay_spread_hi=0.999)")
    if block.count(mid) == 1:
        return block.replace(mid, "                          dm_state=True,", 1)
    if block.count(end) == 1:
        return block.replace(end, "                          dm_state=True)", 1)
    raise AssertionError('spread lines not found exactly once')


def with_comment_after_header(block, comment):
    first_nl = block.index(NL)
    return block[:first_nl] + NL + comment + block[first_nl:]


P2 = ROOT + '/train_ab.py'
s = open(P2, encoding='utf-8').read()
if "    if arch == 'v53dn':" in s:
    print('train_ab.py: already patched')
else:
    ERRATUM = ("        # [2026-11-28 勘误] 本变体的全部 run 在 kv_loga 初始化 bug（2026-11-22 引入）之后训练："
               "逐头衰减散布未生效（统一初值 γ=0.98）。此处显式不传 kv_decay_spread，与实际训练配方一致。")
    for arch in ('v53dms', 'v53dml', 'v53dmq', 'v53dmh'):
        a, b, block = arch_block(s, arch)
        s = s[:a] + with_comment_after_header(drop_spread(block), ERRATUM) + s[b:]

    a, b, dms_block = arch_block(s, 'v53dms')
    a2, b2, dme_block = arch_block(s, 'v53dme')
    dme_ns = dme_block.replace("    if arch == 'v53dme':", "    if arch == 'v53dme_ns':", 1)
    dme_ns = with_comment_after_header(drop_spread(dme_ns),
                                       "        # v5.3DME_NS：v53dme 的统一初值版（散布未生效时的实际配方）——复现 dme@80k / dme_t1024 的训练；" + NL +
                                       "        #        dme@40k 本身在 bug 之前训练（带散布），仍由 v53dme 复现")
    dn = dms_block.replace("    if arch == 'v53dms':", "    if arch == 'v53dn':", 1)
    assert dn.count("mem_heads=3, mem_force=True,") == 1
    dn = dn.replace("mem_heads=3, mem_force=True,", "mem_heads=0, mem_force=False,", 1)
    dn = with_comment_after_header(dn,
                                   "        # v5.3DN：MEM 永久头消融——dms 的真实配方（统一初值）+ mem_heads=0：" + NL +
                                   "        #        前 3 个头不再强制零衰减/β=1，8 个头全部学习衰减（单旋钮，对照 dms@80k）。" + NL +
                                   "        #        state_split 保留（aux 读出 o_read/o_mix 不变）。参数量与 dms 相同。")
    assert 'kv_decay_spread' not in dn.split('return OpenASH_V3', 1)[1]
    assert 'kv_decay_spread' not in dme_ns.split('return OpenASH_V3', 1)[1]
    anchor = "    if arch == 'v53rf1':"
    assert s.count(anchor) == 1
    s = s.replace(anchor, dn + dme_ns + anchor, 1)
    ast.parse(s)
    open(P2, 'w', encoding='utf-8', newline='').write(s)
    print('train_ab.py: dms/dml/dmq/dmh truthfully declare uniform init; added v53dn and v53dme_ns (parsed OK before write)')

# ---------- 4) 自检 ----------
sys.path.insert(0, ROOT)
import torch
import train_ab

print()
print('=== 全新构建自检（seed 2024）：第 0 层 mem_heads / spread / kv_loga 逐头 / 参数量 ===')
for arch in ('v53dm', 'v53dme', 'v53dme_ns', 'v53dms', 'v53dml', 'v53dmq', 'v53dmh', 'v53dn', 'v53dmg', 'v53k'):
    torch.manual_seed(2024)
    m = train_ab.build(arch)
    a = m.decoder_layers[0].self_attention_linear
    n = sum(p.numel() for p in m.parameters())
    print('%-11s mem_heads=%d spread=%-5s | %s | %.1fM' % (
        arch, a.mem_heads, a.kv_decay_spread,
        ' '.join('%+.2f' % v for v in a.kv_loga.detach().tolist()), n / 1e6))
    del m
