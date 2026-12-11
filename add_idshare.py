# -*- coding: utf-8 -*-
"""add_idshare.py — 一次性补丁（跑一次，dyR 的链结束之后才跑；链运行期间不改已跟踪的源码）：给 dm 系加上构造开关
    mem_identity_share——MEM 头的键里，身份段（码本）与学习扩展段各自归一化后按 sqrt(占比) 拼接，身份段恰占 mem_identity_share 的能量。
    这是 GM-3 的做法（baseline_gdn_mem.py，召回 +0.054 → +0.117 / +0.146）搬进 dm 系；dy 里这个占比自然只有 2%–10%。

    默认 None = 不约束 = 联合归一化，此前全部变体逐位不变（regress_idshare.py 在 dy@80k 的权重上逐位验证）。
    只在 MEM 头（头 0..mem_heads-1）上生效，WRITE 头不变。实现方式：在进融合打包核 / eager 拼接之前把两段各自缩放好，
    随后的联合归一化对「两段范数分别为 sqrt(s) 与 sqrt(1-s)」的向量近似恒等——不需要改 fla_pack.py 的 Triton 核。
    train_ab.py 新增 arch v53dyi = v53dy + mem_identity_share=0.5（零新增参数，同种子下初始权重与 v53dy 逐位相同）。

    每处替换都核对出现次数，对不上就中止、不写任何文件。"""
import re
import sys

R = 'F:/OpenASH2605/'
out, fail = {}, []

SIG_OLD = 'dm_dynroute=False, dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False, state_pos=False, pos_rows=384, pos_rank=64, lean=False, dm_dim=96):'
SIG_NEW = 'dm_dynroute=False, dm_qnorm=False, dm_heads=4, dm_shift=False, kv_shift=False, state_pos=False, pos_rows=384, pos_rank=64, lean=False, dm_dim=96, mem_identity_share=None):'
PASS_RE = re.compile(r'^([ \t]*)state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim\)$', re.M)
PASS_NEW = r'\1state_pos=state_pos, pos_rows=pos_rows, pos_rank=pos_rank, lean=lean, dm_dim=dm_dim,' + '\n' \
           r'\1mem_identity_share=mem_identity_share)'

ATTR_OLD = '        self.mem_force = mem_force\n'
ATTR_NEW = ATTR_OLD + (
    '        # v5.3DYI（2026-12-11）：MEM 头的键里身份段（码本）与学习扩展段各自归一化后按 sqrt(占比) 拼接，身份段恰占\n'
    '        #   mem_identity_share 的能量（GM-3 的做法搬进 dm 系；dy 里这个占比自然只有 2%–10%）。None = 不约束 = 联合归一化，\n'
    '        #   此前全部变体逐位不变。只在 MEM 头（头 0..mem_heads-1）上生效，WRITE 头不变。\n'
    "        assert mem_identity_share is None or (kv_channel and state_split and mem_heads > 0\n"
    '                                             and kv_dim is not None and kv_dim > int(dim_size // heads)\n'
    '                                             and 0.0 < mem_identity_share < 1.0), \\\n'
    "            'v5.3DYI: mem_identity_share requires the MEM heads of a wide-key main memory (kv_channel + state_split + kv_dim > d_head)'\n"
    '        self.mem_identity_share = None if mem_identity_share is None else float(mem_identity_share)\n')

HELPER_OLD = '    def _kv_out(self, o_p):\n'
HELPER_NEW = (
    '    def _id_share(self, c_tok, kx):\n'
    '        """v5.3DYI：MEM 头（头 0..mem_heads-1）的键两段各自归一化后按 sqrt(占比) 缩放；其余头原样。关闭时两个输入原样返回。\n'
    '        c_tok: (B, d_head, S, H) 的身份段来源；kx: (B, S, H, kv_dh − d_head) 的学习扩展段。"""\n'
    '        s, mh = self.mem_identity_share, self.mem_heads\n'
    '        if s is None:\n'
    '            return c_tok, kx\n'
    '        cf = c_tok[..., :mh].float()\n'
    '        xf = kx[:, :, :mh].float()\n'
    '        c_tok = torch.cat([(cf * (math.sqrt(s) / (cf.norm(dim=1, keepdim=True) + 1e-6))).to(c_tok.dtype), c_tok[..., mh:]], dim=-1)\n'
    '        kx = torch.cat([(xf * (math.sqrt(1.0 - s) / (xf.norm(dim=-1, keepdim=True) + 1e-6))).to(kx.dtype), kx[:, :, mh:]], dim=1)\n'
    '        return c_tok, kx\n'
    '\n' + HELPER_OLD)

EAGER_RE = re.compile(
    r'^([ \t]*)k_x = self\.k_extra_proj\(x\)\.view\(bx, sx, self\.heads, self\.kv_dh - self\.d_head\) \\\n'
    r'[ \t]*\.permute\(0, 2, 1, 3\)\.float\(\) +# \(B,H,S,extra\)\n', re.M)
EAGER_NEW = (
    r'\1_kx_raw = self.k_extra_proj(x).view(bx, sx, self.heads, self.kv_dh - self.d_head)' + '\n'
    r'\1if self.mem_identity_share is not None:' + '\n'
    r'\1    # v5.3DYI：MEM 头的两段各自缩放好再拼接（与下面融合打包路径是同一套数学）' + '\n'
    r'\1    _ct, _kx_raw = self._id_share(c_tok, _kx_raw)' + '\n'
    r'\1    cc_perm = _ct.permute(0, 3, 2, 1)' + '\n'
    r'\1k_x = _kx_raw.permute(0, 2, 1, 3).float()' + '\n')

PACK_OLD = (
    '                    qq_f, kk_f, vv_f, g_f, beta_f, _klast = _fpack.fla_pack(\n'
    '                        qq, c_tok, kx_b, log_a, self.kv_beta, self.kv_beta_w, self.kv_beta_b, _kp0, _mh, _sh,\n')
PACK_NEW = (
    '                    _ct = c_tok\n'
    '                    if self.mem_identity_share is not None and kx_b is not None:\n'
    '                        # v5.3DYI：MEM 头的两段在进打包核之前各自缩放好（核内随后的联合归一化对此近似恒等）\n'
    '                        _ct, kx_b = self._id_share(c_tok, kx_b.permute(0, 2, 1, 3))\n'
    '                        kx_b = kx_b.permute(0, 2, 1, 3)\n'
    '                    qq_f, kk_f, vv_f, g_f, beta_f, _klast = _fpack.fla_pack(\n'
    '                        qq, _ct, kx_b, log_a, self.kv_beta, self.kv_beta_w, self.kv_beta_b, _kp0, _mh, _sh,\n')

DYI_OLD = "    if arch == 'v53dz':\n"
DYI_NEW = (
    "    if arch == 'v53dyi':\n"
    "        # v5.3DYI（2026-12-11）：dy + MEM 键里身份段占一半能量——GM-3 的发现搬进 dm 系（dy 里这个占比自然只有 2%–10%）。\n"
    "        #   与 dy 只差一个构造开关 mem_identity_share=0.5：MEM 头（3 个永久头）的键由「96 维身份 + 160 维学习扩展联合归一化」\n"
    "        #   改成两段各自归一化后按 sqrt(0.5) 拼接；WRITE 头、侧记忆、其余全部不变。零新增参数（105,494,237）；\n"
    "        #   同种子下初始权重与 v53dy 逐位相同（构造开关不消耗随机数）。\n"
    "        m = OpenASH_V3(VOC, HID, 8, 5, max_seq_len=2048, model_flag='train',\n"
    "                       use_fused=True, use_decay=True, pre_norm=True, ffn_act='silu',\n"
    "                       decay_init=(0.0001, 0.35), decay_v_std=0.04,\n"
    "                       kv_channel=True, kv_decay=0.98, kv_norm_keys=True, kv_beta=True,\n"
    "                       kv_dim=256, kv_backend='delta_fla', kv_beta_init=4.0,\n"
    "                       short_conv=True, moe_ffn=True, moe_experts=2, state_split=True,\n"
    "                       mem_heads=3, mem_force=True, ffn_hidden=3712, kv_out_gdn=True,\n"
    "                       kv_beta_tok=True, use_read=False,\n"
    "                       dm_state=True,\n"
    "                       dm_gate=True, kv_shift=True, no_pos=True, pure_read=True, lean=True, mem_identity_share=0.5)\n"
    "        with torch.no_grad():\n"
    "            m.em.weight.normal_(0.0, 0.5773502691896258)\n"
    "            m.em.weight[0].zero_()\n"
    "        m.pos_em = None\n"
    "        return m\n"
    + DYI_OLD)

# ---- open_ash_v3.py ----
raw = open(R + 'open_ash_v3.py', encoding='utf-8', newline='').read()
nl = '\r\n' if '\r\n' in raw else '\n'          # 工作区可能是 CRLF：先按 LF 打补丁，写回时还原
s = raw.replace('\r\n', '\n')
n = s.count(SIG_OLD)
if n != 3:
    fail.append('signature tail: expected 3, found %d' % n)
t = s.replace(SIG_OLD, SIG_NEW)
n = len(PASS_RE.findall(t))
if n != 2:
    fail.append('pass-through: expected 2, found %d' % n)
t = PASS_RE.sub(PASS_NEW, t)
for old, new, tag in ((ATTR_OLD, ATTR_NEW, 'attr'), (HELPER_OLD, HELPER_NEW, 'helper'), (PACK_OLD, PACK_NEW, 'pack')):
    n = t.count(old)
    if n != 1:
        fail.append('%s: expected 1, found %d' % (tag, n))
        continue
    t = t.replace(old, new)
n = len(EAGER_RE.findall(t))
if n != 1:
    fail.append('eager: expected 1, found %d' % n)
else:
    t = EAGER_RE.sub(EAGER_NEW, t)
if fail:
    print('FAILED (nothing written):')
    for f in fail:
        print('  ', f)
    sys.exit(1)
compile(t, 'open_ash_v3.py', 'exec')
out['open_ash_v3.py'] = t.replace('\n', nl)

# ---- train_ab.py ----
raw = open(R + 'train_ab.py', encoding='utf-8', newline='').read()
nl2 = '\r\n' if '\r\n' in raw else '\n'
s = raw.replace('\r\n', '\n')
n = s.count(DYI_OLD)
if n != 1:
    print('FAILED (nothing written): train_ab v53dz anchor: expected 1, found %d' % n)
    sys.exit(1)
t = s.replace(DYI_OLD, DYI_NEW)
compile(t, 'train_ab.py', 'exec')
out['train_ab.py'] = t.replace('\n', nl2)

if '--check' in sys.argv:
    print('check only: every replacement matched its expected count; nothing written')
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('patched', k, len(v.splitlines()), 'lines')
