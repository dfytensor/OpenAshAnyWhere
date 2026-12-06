# -*- coding: utf-8 -*-
"""patch_fla_pack.py — 把 FLA 输入打包的融合内核（v5.4-FP，fla_pack.py）接进 open_ash_v3.py 的 `if qq is not None:` 分支。
默认关闭（OPENASH_TRITON_FUSE 未设时 `_pack` 恒为 False）：eager 路径的两段代码被原样搬进 `else:` 分支，只改缩进，
由脚本按锚点从文件里切出来、逐字移动（不手工重打）。用法：python patch_fla_pack.py
"""
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
p = r'F:\OpenASH2605\open_ash_v3.py'
raw = open(p, 'rb').read().decode('utf-8')
nl = '\r\n' if '\r\n' in raw else '\n'
src = raw.replace('\r\n', '\n')

if 'v5.4-FP' in src:
    print('already patched (v5.4-FP present) - nothing to do')
    sys.exit(0)


def once(text, s):
    assert text.count(s) == 1, 'anchor not found exactly once: %r' % s[:70]
    return text.index(s)


def indent_block(block, n=4):
    return ''.join((' ' * n + line if line.strip() else line) for line in block.splitlines(True))


# ---- 区域 A：eager 的宽键 / 归一化 / 每头 β（整段搬进 `if not _pack:`）----
a0 = once(src, "        if qq is not None:\n            cc_perm = c_tok.permute(0, 3, 2, 1)\n")
a1 = once(src, "                kk = kk * self.kv_beta.view(1, -1, 1, 1).to(kk.dtype)\n")
a1_end = a1 + len("                kk = kk * self.kv_beta.view(1, -1, 1, 1).to(kk.dtype)\n")
assert a0 < a1_end
head = "        if qq is not None:\n"
block_a = src[a0 + len(head):a1_end]
assert block_a.startswith("            cc_perm = c_tok.permute(0, 3, 2, 1)\n")
new_a = head + '''            # v5.4-FP：这一层的 FLA 输入打包能否走融合内核。条件就是 dmk 的配置：归一化键 + 每头 β + 逐 token β 门、
            #   无位置调制、查询不做 L2 归一化、值 = 键、键不比身份窄、log_a 是 fp32、c_tok 是 fp32 或 bf16。不满足则下面的 eager 路径原样执行。
            #   单步增量解码（sx == 1 且带状态）要走下面的 eager 中间量 kk，不经融合内核
            _decode1 = (s_kv is not None and sx == 1) and self.kv_backend in ('delta_fla', 'delta_chunk')
            _pack = (_FUSE_FLAPACK and not _decode1 and _use_fused(c_tok) and self.kv_norm_keys and self.kv_beta is not None and self.kv_beta_tok
                     and not getattr(self, 'pos_mod', False) and not self.kv_q_l2norm
                     and self.kv_value_proj is None
                     and not (self.kv_v_dim is not None and self.kv_v_dim > self.kv_dh)
                     and self.kv_dh >= self.d_head and self.kv_backend == 'delta_fla'
                     and c_tok.dtype in (torch.float32, torch.bfloat16) and log_a.dtype == torch.float32)
            if not _pack:
''' + indent_block(block_a)
src = src[:a0] + new_a + src[a1_end:]

# ---- 区域 B：eager 的 q / k / v / g / β 组装与 MEM 头移位（整段搬进 `else:`），前面加上融合分支 ----
b0 = once(src, "                r = None\n                # ---- v3.6/v3.9：delta-rule 写入（FLA kernel 或自研分块 torch 版）----\n")
b1 = once(src, "                        k_prev_new = (mem_k_last, k_prev_new[1])\n")
b1_end = b1 + len("                        k_prev_new = (mem_k_last, k_prev_new[1])\n")
assert b0 < b1_end
block_b = src[b0:b1_end]
assert block_b.startswith("                r = None\n") and block_b.endswith("k_prev_new = (mem_k_last, k_prev_new[1])\n")
eager_b = block_b[len("                r = None\n"):]
new_b = '''                r = None
                if _pack:
                    # v5.4-FP：FLA 输入打包的融合内核（fla_pack.py）——与 else 分支的 eager 路径是同一套数学
                    _sh = bool(self.kv_shift and self.state_split)
                    _mh = self.mem_heads if self.state_split else 0
                    _kp0 = k_prev[0] if (_sh and k_prev is not None and k_prev[0] is not None) else None
                    kx_b = (self.k_extra_proj(x).view(bx, sx, self.heads, self.kv_dh - self.d_head).permute(0, 2, 1, 3)
                            if self.kv_dh > self.d_head else None)
                    qq_f, kk_f, vv_f, g_f, beta_f, _klast = _fpack.fla_pack(
                        qq, c_tok, kx_b, log_a, self.kv_beta, self.kv_beta_w, self.kv_beta_b, _kp0, _mh, _sh)
                    if _sh:
                        k_prev_new = (_klast, k_prev_new[1])
                else:
''' + indent_block(eager_b)
src = src[:b0] + new_b + src[b1_end:]

# ---- 顶部：加载模块 ----
old_imp = "if _TRITON_FUSE:\n    import fused_norm_ops as _fused\n"
assert src.count(old_imp) == 1
src = src.replace(old_imp, "if _TRITON_FUSE:\n    import fused_norm_ops as _fused\n    import fla_pack as _fpack        # v5.4-FP：FLA 输入打包\n"
                           "# v5.4-FP：FLA 输入打包的融合内核，随 OPENASH_TRITON_FUSE 一起启用；设 OPENASH_TRITON_FUSE_FLAPACK=0 可单独关闭（测试用）\n"
                           "_FUSE_FLAPACK = os.environ.get('OPENASH_TRITON_FUSE_FLAPACK', '1') == '1'\n")

open(p, 'wb').write(src.replace('\n', nl).encode('utf-8'))
print('patched open_ash_v3.py: v5.4-FP wired in (default off; eager blocks moved verbatim into the else branches)')
