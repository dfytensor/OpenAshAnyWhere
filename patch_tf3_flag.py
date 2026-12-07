# -*- coding: utf-8 -*-
"""patch_tf3_flag.py — 一次性补丁（跑一次）：把 MoE 全选中快路径挪到 OPENASH_TRITON_FUSE3 开关后面。
   原因：它让 x 的四路梯度贡献的加法结合顺序变了，TF2 配置下 348 个梯度张量里有 2 个差 1e-10，不再逐位可复现；
   挪到新开关后面，此前所有配置（默认、现行链、第二批、TF2 / NOPE-1）保持逐位不变。每处替换前核对锚点存在。"""
import sys

fail = []


def patch(path, pairs):
    s = open(path, encoding='utf-8').read()
    for old, new in pairs:
        if s.count(old) != 1:
            fail.append('%s: anchor count %d for %r' % (path, s.count(old), old[:60]))
            continue
        s = s.replace(old, new)
    open(path, 'w', encoding='utf-8', newline='').write(s)


R = r'F:\OpenASH2605'
patch(R + r'\open_ash_v3.py', [
    ("        if self.topk >= len(self.experts) and getattr(self, 'fast_all_selected', True):",
     "        if self.topk >= len(self.experts) and _FUSE3 and getattr(self, 'fast_all_selected', True):"),
    ("            # v5.6（2026-12-07）：全部专家都被选中（topk ≥ 专家数；dmk 是 2 选 2）时的等价写法。",
     "            # v5.6（2026-12-07，OPENASH_TRITON_FUSE3）：全部专家都被选中（topk ≥ 专家数；dmk 是 2 选 2）时的等价写法。"),
    ("            #   前向与反向的数值逐位不变（hash_fused_step.py 的梯度哈希验证）。",
     "            #   前向逐位不变；梯度只差 fp32 末位（x 的四路梯度贡献的加法结合顺序变了，348 个张量里 2 个差 1e-10），\n"
     "            #   所以放在 OPENASH_TRITON_FUSE3 后面，不与此前的配置混用（hash_fused_step.py 验证）。"),
    ("_TRITON_FUSE2 = os.environ.get('OPENASH_TRITON_FUSE2', '0') == '1'",
     "# v5.6-TF3（2026-12-07）：第四批——衰减最大值扫描的反向重写（fused_decay_ops.py，由 triton_ops.py 调用）+ MoE 全选中快路径\n"
     "#   （见 MoEFeedForward）。默认关闭 = 此前所有配置逐位不变；OPENASH_TRITON_FUSE3=1 时启用，设计上与上面五个开关同时开。\n"
     "#   只差 fp32 末位。\n"
     "_FUSE3 = os.environ.get('OPENASH_TRITON_FUSE3', '0') == '1'\n"
     "_TRITON_FUSE2 = os.environ.get('OPENASH_TRITON_FUSE2', '0') == '1'"),
])
patch(R + r'\test_tf3_speed.py', [
    ("    tops._FUSE3 = CFG[name]",
     "    tops._FUSE3 = CFG[name]\n    O._FUSE3 = CFG[name]"),
    ("第三批之外的 TF3（衰减最大值扫描的反向重写，OPENASH_TRITON_FUSE3）",
     "第四批 TF3（衰减最大值扫描的反向重写 + MoE 全选中快路径，OPENASH_TRITON_FUSE3）"),
    ("衰减扫描反向改用 fused_decay_ops（开关在脚本内切换）",
     "衰减扫描反向改用 fused_decay_ops，MoE 走全选中快路径（两个开关在脚本内一起切换）"),
    ("   1. 前向 loss 逐位相同（TF3 只改反向）",
     "   1. 前向 loss 逐位相同（TF3 只改反向与梯度的加法结合顺序）"),
])
patch(R + r'\run_hash_fused.sh', [
    ("#     tf2          ：再加 OPENASH_TRITON_FUSE2=1（第三批融合）",
     "#     tf2          ：再加 OPENASH_TRITON_FUSE2=1（第三批融合）\n"
     "#     tf3          ：再加 OPENASH_TRITON_FUSE3=1（第四批：衰减扫描反向重写 + MoE 全选中快路径）"),
    ("unset OPENASH_FLA_BF16_IN OPENASH_CE_BF16_GEMM OPENASH_TRITON_FUSE2 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK",
     "unset OPENASH_FLA_BF16_IN OPENASH_CE_BF16_GEMM OPENASH_TRITON_FUSE2 OPENASH_TRITON_FUSE3 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK"),
    ('if [ "$2" = "new" ] || [ "$2" = "tf2" ]; then', 'if [ "$2" = "new" ] || [ "$2" = "tf2" ] || [ "$2" = "tf3" ]; then'),
    ('if [ "$2" = "tf2" ]; then export OPENASH_TRITON_FUSE2=1; fi',
     'if [ "$2" = "tf2" ] || [ "$2" = "tf3" ]; then export OPENASH_TRITON_FUSE2=1; fi\n'
     'if [ "$2" = "tf3" ]; then export OPENASH_TRITON_FUSE3=1; fi'),
])
patch(R + r'\run_tf3_checks.sh', [
    ('bash run_hash_fused.sh hash_fused_step_tf3_tf2.out tf2',
     'bash run_hash_fused.sh hash_fused_step_tf3_tf2.out tf2\nbash run_hash_fused.sh hash_fused_step_tf3_tf3.out tf3'),
    ("for cfg in chain new tf2; do", "for cfg in chain new tf2 tf3; do"),
    ("grep -E '^1\\)|^2\\)|^3\\)' hash_fused_step_tf2.out > /tmp/h3_tf2.txt",
     "grep -E '^1\\)|^2\\)|^3\\)' hash_fused_step_tf2.out > /tmp/h3_tf2.txt\n"
     "grep -E '^1\\)|^2\\)|^3\\)' hash_fused_step_tf3_tf3.out > /tmp/h3_tf3.txt"),
    ("  if cmp -s /tmp/h3_$cfg.txt /tmp/h3_now_$cfg.txt; then",
     "  if [ \"$cfg\" = \"tf3\" ]; then echo \"tf3 (fourth batch) hash recorded: $(cat /tmp/h3_now_tf3.txt | tr '\\n' ' ')\"; continue; fi\n"
     "  if cmp -s /tmp/h3_$cfg.txt /tmp/h3_now_$cfg.txt; then"),
])
if fail:
    print('FAILED anchors:'); [print('  ', f) for f in fail]; sys.exit(1)
print('patched OK')
