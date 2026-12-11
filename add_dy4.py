# -*- coding: utf-8 -*-
"""add_dy4.py — 一次性补丁（跑一次；没有链在跑的时候才跑——改的是已跟踪的文件）：给 train_ab.py 加 arch v53dy4 = v53dy + MEM 头数 3 → 4。
    与 v53dy 的构造逐项相同，只把 mem_heads 从 3 改成 4：主记忆 8 个头里前 4 个是永久头（零衰减、β = 1、移位写入 + 查询绑定），其余 4 个是学习衰减的
    WRITE 头。零新增参数（所有形状只由 heads = 8 决定）；默认路径（其余全部变体）逐位不变——本补丁不碰 open_ash_v3.py。
    新块插在 v53dyi 块之后；每处锚点都核对出现次数，已经加过就什么都不做；--check 只核对不写。换行符保持原样。"""
import sys

R = 'F:/OpenASH2605/'
BLOCK = '''    if arch == 'v53dy4':
        # v5.3DY4（2026-12-1x）：dy + MEM 头数 3 → 4（WRITE 头 5 → 4）。与 v53dy 逐项相同，只把 mem_heads 从 3 改成 4：主记忆 8 个头里
        #   前 4 个是永久头（零衰减、β = 1、移位写入 + 查询绑定），其余 4 个是学习衰减的 WRITE 头。零新增参数（所有形状只由 heads = 8 决定）。
        #   其余全部变体的构造逐位不变。预注册见 REPORT_v35.md。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=4, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True)
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
'''
raw = open(R + 'train_ab.py', encoding='utf-8', newline='').read()
nl = '\r\n' if '\r\n' in raw else '\n'
s = raw.replace('\r\n', '\n')
if "    if arch == 'v53dy4':\n" in s:
    print('already patched (v53dy4 exists): nothing to do')
    sys.exit(0)
anchor = 'lean=True, mem_identity_share=0.5)\n'
assert s.count(anchor) == 1, 'anchor (end of the v53dyi constructor call) not found exactly once'
i = s.index(anchor)
j = s.index('        return m\n', i) + len('        return m\n')
assert s[j:j + len('    if arch ==')] == '    if arch ==', 'expected another arch block right after the v53dyi block: %r' % s[j:j + 30]
s = s[:j] + BLOCK + s[j:]
compile(s, 'train_ab.py', 'exec')
if '--check' in sys.argv:
    print('check only: the v53dy4 block would be inserted after the v53dyi block; nothing written')
    sys.exit(0)
open(R + 'train_ab.py', 'w', encoding='utf-8', newline='').write(s.replace('\n', nl))
print('patched train_ab.py', len(s.splitlines()), 'lines')
