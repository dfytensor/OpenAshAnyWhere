# -*- coding: utf-8 -*-
"""add_gm4.py — 一次性补丁（跑一次；模式由 GM-4 的选择规则定下来之后才跑，链运行期间不改已跟踪的源码）。
    --mode share S   GM-4 = gdnm3 + MEM 键里身份段的能量占比从 0.5 改成 S（其余逐项相同，参数与 gdnm3 相同）
    --mode codebook  GM-4 = gdnm3 + 每层一张码本（GM-1–3 五层共用一张 64 维码本；dy 是每层一张）。多出的约 5.9M 参数从 FFN 里出
                     （build_gdn_mem 自动把 intermediate_size 调到总参数 ≤ GDN）。
    两种模式都只加东西：默认路径（gdnm / gdnm2 / gdnm3）逐位不变——打完补丁用 GM-3 原来的冒烟（smoke_gm3.sh）对发射时的七个数字逐位核对。
    每处替换都核对出现次数，对不上就中止、不写任何文件；--check 只核对不写。"""
import re
import sys

R = 'F:/OpenASH2605/'
args = sys.argv[1:]
_i = args.index('--mode') if '--mode' in args else -1
mode = args[_i + 1] if _i >= 0 and len(args) > _i + 1 else None
share = float(args[_i + 2]) if mode == 'share' and len(args) > _i + 2 else None
assert mode in ('share', 'codebook') and (mode != 'share' or 0.0 < (share or 0.0) < 1.0), 'usage: add_gm4.py [--check] --mode share S | --mode codebook'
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


# ---------------- baseline_gdn_mem.py (codebook mode only) ----------------
if mode == 'codebook':
    s, nl = load('baseline_gdn_mem.py')
    s = rep(s, '                 mem_read_norm: bool = False, mem_identity_share=None):\n        super().__init__(config)\n',
            '                 mem_read_norm: bool = False, mem_identity_share=None, per_layer_codebook=False):\n        super().__init__(config)\n', 1, 'model-sig')
    s = rep(s, '        self.codebook = nn.Embedding(config.vocab_size, mem_rank)\n        for layer in self.layers:\n'
               '            layer.attn = GDNWithMem(layer.attn, MemHeads(config.hidden_size, self.codebook, mem_heads, mem_kv, mem_id, mem_rank,\n',
               '        # GM-4（每层一张码本）：五层各有一张 23004 × 64 的码本，注册成模型顶层的 ModuleList；GM-1–3 是五层共用一张（dy 是每层一张）。\n'
               '        #   默认关闭 = 共用一张，构造顺序与此前逐位相同。\n'
               '        if per_layer_codebook:\n'
               '            self.codebooks = nn.ModuleList(nn.Embedding(config.vocab_size, mem_rank) for _ in self.layers)\n'
               '        else:\n'
               '            self.codebook = nn.Embedding(config.vocab_size, mem_rank)\n'
               '        for i, layer in enumerate(self.layers):\n'
               '            codebook = self.codebooks[i] if per_layer_codebook else self.codebook\n'
               '            layer.attn = GDNWithMem(layer.attn, MemHeads(config.hidden_size, codebook, mem_heads, mem_kv, mem_id, mem_rank,\n', 1, 'model-codebook')
    s = rep(s, '        self.post_init()\n        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.02)\n',
               '        self.post_init()\n        for codebook in (self.codebooks if per_layer_codebook else [self.codebook]):\n'
               '            nn.init.normal_(codebook.weight, mean=0.0, std=0.02)\n', 1, 'model-init')
    s = rep(s, '    def __init__(self, config, mem_read_norm: bool = False, mem_identity_share=None):\n        super().__init__(config)\n'
               '        self.model = GatedDeltaNetMemModel(config, mem_read_norm=mem_read_norm, mem_identity_share=mem_identity_share)\n',
               '    def __init__(self, config, mem_read_norm: bool = False, mem_identity_share=None, per_layer_codebook=False):\n'
               '        super().__init__(config)\n'
               '        self.model = GatedDeltaNetMemModel(config, mem_read_norm=mem_read_norm, mem_identity_share=mem_identity_share,\n'
               '                                         per_layer_codebook=per_layer_codebook)\n', 1, 'lm-sig')
    s = rep(s, 'def build_gdn_mem(intermediate_size=None, layers=5, read_norm=False, identity_share=None):',
               'def build_gdn_mem(intermediate_size=None, layers=5, read_norm=False, identity_share=None, per_layer_codebook=False):', 1, 'build-sig')
    s = rep(s, '        return GatedDeltaNetMemForCausalLM(cfg, mem_read_norm=read_norm, mem_identity_share=identity_share)',
               '        return GatedDeltaNetMemForCausalLM(cfg, mem_read_norm=read_norm, mem_identity_share=identity_share,\n'
               '                                        per_layer_codebook=per_layer_codebook)', 1, 'build-call')
    if not fail:
        compile(s, 'baseline_gdn_mem.py', 'exec')
        out['baseline_gdn_mem.py'] = s.replace('\n', nl)

# ---------------- train_ab.py ----------------
s, nl = load('train_ab.py')
if mode == 'share':
    body = (
        "    if arch == 'gdnm4':\n"
        "        # GM-4（%s）：与 gdnm3 只差一处——MEM 键里身份段的能量占比从 0.5 改成 %s。参数与 gdnm3 相同。\n"
        "        import baseline_gdn_mem\n"
        "        return baseline_gdn_mem.FlaMemWrapper(baseline_gdn_mem.build_gdn_mem(read_norm=True, identity_share=%s))\n" % ('2026-12-1x', share, share))
else:
    body = (
        "    if arch == 'gdnm4':\n"
        "        # GM-4（每层一张码本）：与 gdnm3 只差一处——五层各有一张 23004 × 64 的码本（GM-1–3 五层共用一张；dy 是每层一张）。\n"
        "        #   多出的约 5.9M 参数从 FFN 里出（build_gdn_mem 自动把 intermediate_size 调到总参数 ≤ GDN）。\n"
        "        import baseline_gdn_mem\n"
        "        return baseline_gdn_mem.FlaMemWrapper(\n"
        "            baseline_gdn_mem.build_gdn_mem(read_norm=True, identity_share=0.5, per_layer_codebook=True))\n")
s = rep(s, "    if arch in ('m2', 'gdn', 'dn'):\n", body + "    if arch in ('m2', 'gdn', 'dn'):\n", 1, 'train-ab')
if not fail:
    compile(s, 'train_ab.py', 'exec')
    out['train_ab.py'] = s.replace('\n', nl)

# ---------------- test_gdn_mem.py ----------------
s, nl = load('test_gdn_mem.py')
if mode == 'share':
    s = rep(s, "if V == 'gdnm3':\n", "if V in ('gdnm3', 'gdnm4'):\n", 1, 'test-cond')
    s = rep(s, "    B_ = ids.shape[0]\n", "    B_ = ids.shape[0]\n    target = layers_[0].attn.mem.identity_share        # gdnm3 是 0.5；gdnm4 是它自己的占比\n", 1, 'test-target')
    s = rep(s, "            layer.attn.mem.identity_share = 0.5\n", "            layer.attn.mem.identity_share = target\n", 1, 'test-restore')
    s = rep(s, "    worst = max(abs(s - 0.5) for s in shares)\n    c5 = worst < 1e-3 and min(abs(s - 0.5) for s in shares_ctrl) > 0.05",
               "    worst = max(abs(s - target) for s in shares)\n    c5 = worst < 1e-3 and min(abs(s - target) for s in shares_ctrl) > 0.05", 1, 'test-share')
    s = rep(s, "'5) 键里身份段的能量占比（各层）：%s | 离 0.5 最远 %.2e |", "'5) 键里身份段的能量占比（各层；目标 %.2f）：%s | 离目标最远 %.2e |", 1, 'test-print')
    s = rep(s, "        ' '.join('%.5f' % s for s in shares), worst,", "        target, ' '.join('%.5f' % s for s in shares), worst,", 1, 'test-print-args')
else:
    s = rep(s, "c2 = n <= G.GDN_PARAMS and len(sd_keys) == 1 and len(mem_keys) == exp_mem\n",
               "exp_cb = 5 if V == 'gdnm4' else 1                       # 码本在 state_dict 里出现的次数：GM-4（每层一张）是 5，其余共用一张是 1\n"
               "c2 = n <= G.GDN_PARAMS and len(sd_keys) == exp_cb and len(mem_keys) == exp_mem\n", 1, 'test-cb')
if not fail:
    compile(s, 'test_gdn_mem.py', 'exec')
    out['test_gdn_mem.py'] = s.replace('\n', nl)

if fail:
    print('FAILED (nothing written):')
    for f in fail:
        print('  ', f)
    sys.exit(1)
if '--check' in args:
    print('check only (mode %s%s): every replacement matched its expected count; nothing written' % (mode, '' if share is None else ' %g' % share))
    sys.exit(0)
for k, v in out.items():
    open(R + k, 'w', encoding='utf-8', newline='').write(v)
    print('patched', k, len(v.splitlines()), 'lines')
