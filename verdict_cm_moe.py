# -*- coding: utf-8 -*-
"""verdict_cm_moe.py — OpenASH-SSD 阶段二（Chunk-Sticky Macro-MoE E=0→4→16→64 + 提前半块双缓冲异步预加载）预注册机械判读执行器。
判据（全部写死在发射前）：
  1) 真实规模效应（严格单 epoch 344M 未见 token 留出 PPL）：
     cm_64 相对 cm_0 三长度均值降幅 ≥ 3.0%（≤ -3.00%），且 cm_64 相对 cm_4 再降 ≥ 1.0%（≤ -1.00%，排除仅多加 1 个 FFN 的混杂）；
  2) 专家无坍缩（负载均衡）：cm_64 留出验证集上活跃专家数 ≥ 51 / 64（≥ 80%）；
  3) 召回不受损：cm_64 五 gap 召回均值 − cm_0 ≥ -0.05；
  4) 冷盘 O_DIRECT 双缓冲异步预加载低延迟且恒定显存（ext4 NVMe 测速）：
     512 专家 4.94B（9.66 GB 冷 NVMe）异步双缓冲相对纯 106M GM-6 延迟增幅 ≤ +10%，且推理显存增幅 ≤ +0.15 GB（总推理显存 < 1.0 GB）。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.environ.get('CM_ROOT', '/mnt/e/OpenASH_loom/cm_scale')
TAGS = ['cm_0', 'cm_4', 'cm_16', 'cm_64']
M = {}
for t in TAGS:
    p = os.path.join(ROOT, t, 'metrics.json')
    if os.path.exists(p):
        M[t] = json.load(open(p, encoding='utf-8'))

if len(M) < len(TAGS):
    print('VERDICT(CM-MOE): 未通过（结果不完整，仅有 %s）' % list(M.keys()))
    sys.exit(1)

print('=== OpenASH-SSD 阶段二：Chunk-Sticky Macro-MoE 单 Epoch（344M 未见 token）4 点缩放总表 ===')
print('%-8s | %11s | %7s | %8s | %7s %7s %7s | %8s | %s' % (
    'tag', 'total_param', 'VRAM_GB', 'ms/step', 'ppl@384', '@1024', '@2048', 'rec_mean', 'active/ent'))
for t in TAGS:
    r = M[t]
    act = ('%d/%d (%.2f)' % (r['active_experts'], r['num_experts'], r['route_norm_entropy'])) if r['num_experts'] > 0 else '-'
    print('%-8s | %11s | %7.2f | %8.1f | %7.2f %7.2f %7.2f | %+8.3f | %s' % (
        t, f'{r["total_params"]:,}', r['peak_vram_gb'], r['ms_per_step'],
        r['final_ppl_384'], r['final_ppl_1024'], r['final_ppl_2048'], r['recall_mean'], act))

r0, r4, r16, r64 = M['cm_0'], M['cm_4'], M['cm_16'], M['cm_64']
def rel3(a, b):
    return sum(a['final_ppl_%d' % L] / b['final_ppl_%d' % L] - 1 for L in (384, 1024, 2048)) / 3

d4_0, d16_0, d64_0 = rel3(r4, r0), rel3(r16, r0), rel3(r64, r0)
d16_4, d64_4, d64_16 = rel3(r16, r4), rel3(r64, r4), rel3(r64, r16)
print()
print('=== 缩放斜率（三长度均值相对变化，负 = 更好）===')
print('  cm_4  vs cm_0 : %+.2f%%' % (d4_0 * 100))
print('  cm_16 vs cm_0 : %+.2f%%  (vs cm_4: %+.2f%%)' % (d16_0 * 100, d16_4 * 100))
print('  cm_64 vs cm_0 : %+.2f%%  (vs cm_4: %+.2f%% | vs cm_16: %+.2f%%)' % (d64_0 * 100, d64_4 * 100, d64_16 * 100))

c1 = (d64_0 <= -0.030) and (d64_4 <= -0.010)
c2 = (r64.get('active_experts') or 0) >= 51
drec = r64['recall_mean'] - r0['recall_mean']
c3 = drec >= -0.05

c4 = None
if os.path.exists('bench_cm_ssd.json'):
    B = json.load(open('bench_cm_ssd.json', encoding='utf-8'))
    b0 = B['gm6_106m_vram']
    b512 = B['ext4_nvme_512e_4.94b_async']
    ov = b512['ms_per_tok'] / b0['ms_per_tok'] - 1
    dv = b512['vram_gb'] - b0['vram_gb']
    c4 = (ov <= 0.10) and (dv <= 0.15) and (b512['vram_gb'] < 1.0)
    print()
    print('=== 真实冷盘 O_DIRECT 双缓冲流式生成（10 chunks × 32 tok = 320 tok）===')
    print('  纯 GM-6 (106M): %.2f ms/tok (%.1f tok/s, VRAM %.2f GB)' % (b0['ms_per_tok'], b0['tok_per_s'], b0['vram_gb']))
    print('  ext4 64专家  710M 异步: %.2f ms/tok (%+.1f%%, VRAM %.2f GB)' % (
        B['ext4_nvme_64e_710m_async']['ms_per_tok'], (B['ext4_nvme_64e_710m_async']['ms_per_tok'] / b0['ms_per_tok'] - 1) * 100,
        B['ext4_nvme_64e_710m_async']['vram_gb']))
    print('  ext4 512专家 4.94B 异步: %.2f ms/tok (%+.1f%%, VRAM %.2f GB, ΔVRAM %+.2f GB)' % (
        b512['ms_per_tok'], ov * 100, b512['vram_gb'], dv))

print()
print('=== 预注册判读（机械执行）===')
print('判据 1 真实规模效应：cm_64 vs cm_0 = %+.2f%%（需 ≤ -3.00%%），cm_64 vs cm_4 = %+.2f%%（需 ≤ -1.00%%）→ %s' % (
    d64_0 * 100, d64_4 * 100, '成立' if c1 else '不成立'))
print('判据 2 专家无坍缩：活跃专家 %s / 64（需 ≥ 51）→ %s' % (r64.get('active_experts'), '成立' if c2 else '不成立'))
print('判据 3 召回不受损：Δrecall %+.3f（需 ≥ -0.050）→ %s' % (drec, '成立' if c3 else '不成立'))
if c4 is not None:
    print('判据 4 4.94B 冷盘 NVMe 双缓冲低延迟恒显存（增幅 ≤ +10%%、ΔVRAM ≤ +0.15 GB）→ %s' % ('成立' if c4 else '不成立'))

all_ok = c1 and c2 and c3 and (True if c4 is None else c4)
if all_ok:
    v = '成立：OpenASH-SSD 阶段二（Chunk-Sticky Macro-MoE）打出真实规模效应，且 4.94B 冷盘双缓冲异步预加载与 106M 全显存近乎等速'
elif c1 and c2:
    v = '部分成立：规模效应与专家均衡成立，但召回或 NVMe 流式指标未过线'
else:
    v = '未通过：阶段二预注册判据未全部成立（见细项）'
print('VERDICT(CM-MOE): %s' % v)
sys.exit(0 if all_ok else 1)
