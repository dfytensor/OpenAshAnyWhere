# -*- coding: utf-8 -*-
"""add_est.py — 一次性补丁（跑一次；没有链在跑的时候才跑——改的是已跟踪的文件）：给 OpenASH_V3 加构造开关 est_head（EST 头：精确槽位转移表，
    est_table.py），并给 train_ab.py 加 arch v53dye = v53dy + est_head=4096。
    est_head=None（默认）= 关闭：不建参数、不进任何分支，此前全部变体逐位不变。
    est_head=A（正整数）：每层多一个 EST 头——
      · 表 E ∈ R^{A × 96}：地址 = 以 t−1 结尾的 token 二元组的哈希，值 = token t 的 96 维身份码（头 0 的那一片 c_tok）；位置 t 用「以当前 token
        结尾的二元组」去查；查无此条时读出为 0。读出做 RMS 归一后经零初始化的 est_W（96 → 768）加进残差：第 0 步与关闭时逐位相同。
      · 状态：表与窗口前最后两个 token id，作为 kv 槽的第 4 个元素随状态携带（只在开了 EST 的模型里出现）。
    每处替换都核对出现次数，对不上就中止、不写任何文件；--check 只核对不写。换行符保持原样。"""
import sys

R = 'F:/OpenASH2605/'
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


# ====================== open_ash_v3.py ======================
s, nl = load('open_ash_v3.py')
if 'est_head' in s:
    print('open_ash_v3.py already patched (est_head present): skipping it')
else:
    # 1) three constructor signatures end with the same text
    s = rep(s, 'lean=False, dm_dim=96, mem_identity_share=None):',
            'lean=False, dm_dim=96, mem_identity_share=None, est_head=None):', 3, 'sig')
    # 2) the two pass-throughs (DecoderLayer -> attention, OpenASH_V3 -> DecoderLayer); the leading newline makes each unique
    L2 = ' ' * 52                                                              # DecoderLayer 里的缩进（52 个空格）
    s = rep(s, '\n' + L2 + 'state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim,\n'
               + L2 + 'mem_identity_share=mem_identity_share)\n',
            '\n' + L2 + 'state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim,\n'
            + L2 + 'mem_identity_share=mem_identity_share, est_head=est_head)\n', 1, 'pass-layer')
    L1 = ' ' * 26                                                              # OpenASH_V3 里的缩进（26 个空格）
    s = rep(s, '\n' + L1 + 'state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim,\n'
               + L1 + 'mem_identity_share=mem_identity_share)\n',
            '\n' + L1 + 'state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim,\n'
            + L1 + 'mem_identity_share=mem_identity_share, est_head=est_head)\n', 1, 'pass-model')
    # 3) constructor body: the switch and the zero-initialised readout
    s = rep(s, '        self.mem_identity_share = None if mem_identity_share is None else float(mem_identity_share)\n',
            '        self.mem_identity_share = None if mem_identity_share is None else float(mem_identity_share)\n'
            '        # v5.3DYE（2026-12-12）：EST 头——精确槽位转移表（est_table.py）。None = 关闭；正整数 A = 槽位数。\n'
            '        #   动机：12-12 的诊断显示 MEM 头读出的瓶颈是线性叠加的表项互相冲淡；槽位表读出是精确的。\n'
            '        #   读出经零初始化的 est_W（d_head → dim_size）加进残差：第 0 步与关闭时逐位相同。要求 dm_state + kv_shift（状态走 kv 槽）。\n'
            '        assert est_head is None or (isinstance(est_head, int) and 0 < est_head <= 1 << 22), \\\n'
            '            \'v5.3DYE: est_head must be None or a positive slot count\'\n'
            '        self.est_head = est_head\n'
            '        if self.est_head is not None:\n'
            '            assert kv_channel and dm_state and kv_shift, \\\n'
            '                \'v5.3DYE: est_head requires the main memory with a side memory and shifted writes (kv_channel + dm_state + kv_shift)\'\n'
            '            self.est_W = nn.Parameter(torch.zeros(self.d_head, dim_size))\n', 1, 'ctor')
    # 4) forward: unpack the 4th slot of the kv slot
    s = rep(s, '        k_prev = None\n        if self.dm_state and isinstance(s_kv, tuple):\n            if len(s_kv) == 3:\n'
               '                s_kv, s_dm_prev, k_prev = s_kv\n            else:\n                s_kv, s_dm_prev = s_kv\n',
            '        k_prev = None\n        est_st = None\n        if self.dm_state and isinstance(s_kv, tuple):\n'
            '            if len(s_kv) == 4:\n'
            '                s_kv, s_dm_prev, k_prev, est_st = s_kv            # v5.3DYE：第 4 个槽位是 EST 头的表状态（只在开了 EST 的模型里出现）\n'
            '            elif len(s_kv) == 3:\n'
            '                s_kv, s_dm_prev, k_prev = s_kv\n            else:\n                s_kv, s_dm_prev = s_kv\n', 1, 'unpack')
    # 5) forward: the EST head at the common tail (full windows and single-step decoding both pass here)
    s = rep(s, '        out = out_l.transpose(1, 2).contiguous().view(b, s, d)\n\n        if self.kv_channel:\n',
            '        if self.est_head is not None:\n'
            '            # v5.3DYE：EST 头的读出加进残差（est_W 零初始化：第 0 步恰好加 0）\n'
            '            out_add, est_st = self._est(ids, c_tok, est_st)\n'
            '        out = out_l.transpose(1, 2).contiguous().view(b, s, d)\n'
            '        if self.est_head is not None:\n'
            '            out = out + out_add.to(out.dtype)\n\n        if self.kv_channel:\n', 1, 'est-call')
    s = rep(s, '                kv_slot = (s_kv_new, s_dm_new, k_prev_new) if self.dm_state else (s_kv_new, k_prev_new)\n',
            '                kv_slot = (s_kv_new, s_dm_new, k_prev_new) if self.dm_state else (s_kv_new, k_prev_new)\n'
            '            if self.est_head is not None:\n'
            '                kv_slot = kv_slot + (est_st,)                 # v5.3DYE：EST 的表状态随 kv 槽携带\n', 1, 'est-slot')
    # 6) the method itself
    s = rep(s, '    def _kv_out(self, o_p):\n',
            '    def _est(self, ids, c_tok, est_st):\n'
            '        """v5.3DYE：EST 头（精确槽位转移表，est_table.py）。值 = 头 0 的 96 维 token 身份码；读出做 RMS 归一（查无此条时为 0）。\n'
            '        状态 =（表 E、窗口前最后两个 token id），由调用方放进 kv 槽。"""\n'
            '        import est_table as _est\n'
            '        b, s = ids.shape\n'
            '        value = c_tok[:, :, :, 0].permute(0, 2, 1).float()                   # (B, S, d_head)\n'
            '        if est_st is None:\n'
            '            E0, p1, p2 = value.new_zeros(b, self.est_head, self.d_head), ids.new_full((b,), -1), ids.new_full((b,), -1)\n'
            '        else:\n'
            '            E0, p1, p2 = est_st\n'
            '        r, E1, (p1, p2) = _est.slot_table(ids, value, E0, p1, p2, self.est_head)\n'
            '        r = r * r.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()\n'
            '        return torch.matmul(r, self.est_W.to(r.dtype)), (E1, p1, p2)\n\n'
            '    def _kv_out(self, o_p):\n', 1, 'est-method')
    if not fail:
        compile(s, 'open_ash_v3.py', 'exec')
        out['open_ash_v3.py'] = s.replace('\n', nl)

# ====================== train_ab.py ======================
s, nl = load('train_ab.py')
if "    if arch == 'v53dye':\n" in s:
    print('train_ab.py already patched (v53dye present): skipping it')
else:
    anchor = 'mem_heads=4, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,\n'
    assert s.count(anchor) == 1, 'anchor (the v53dy4 constructor) not found exactly once'
    i = s.index(anchor)
    j = s.index('        return m\n', i) + len('        return m\n')
    BLOCK = '''    if arch == 'v53dye':
        # v5.3DYE（2026-12-12）：dy + EST 头（精确槽位转移表，est_table.py）。与 v53dy 逐项相同，只多一个构造开关 est_head=4096：
        #   每层多一张 4096 槽位的表，地址 = 以 t−1 结尾的 token 二元组的哈希，值 = token t 的 96 维身份码；位置 t 用「以当前 token 结尾的
        #   二元组」去查，读出经零初始化的 est_W（96 → 768）加进残差——第 0 步与 v53dy 逐位相同。多 5 × 96 × 768 = 368,640 个参数
        #   （105,862,877 = GDN 的 99.6%）。动机与设计见 REPORT「设计草案：EST」。
        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',
                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',
                       decay_init=(0.0001, 0.35), decay_v_std=0.04,
                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,
                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,
                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,
                       mem_heads=3, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,
                       kv_beta_tok=True, use_read=False,
                       dm_state=True,
                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True, est_head=4096)
        with torch.no_grad():
            m.em.weight.normal_(0.0, 0.5773502691896258)
            m.em.weight[0].zero_()
        m.pos_em = None
        return m
'''
    s = s[:j] + BLOCK + s[j:]
    compile(s, 'train_ab.py', 'exec')
    out['train_ab.py'] = s.replace('\n', nl)

if fail:
    print('FAILED (nothing written):')
    for f in fail:
        print('  ', f)
    sys.exit(1)
if '--check' in sys.argv:
    print('check only: every replacement matched its expected count; nothing written (%s)' % ', '.join(out) or 'nothing to do')
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('patched', k, len(v.splitlines()), 'lines')
