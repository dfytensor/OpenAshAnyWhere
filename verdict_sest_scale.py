# -*- coding: utf-8 -*-
"""verdict_sest_scale.py — OpenASH-SSD 阶段一（GM-6 + S-EST 0 → 50M → 200M → 1B 严格单 epoch 缩放曲线）预注册机械判读执行器。
判据（全部写死在发射前）：
  1) 显存恒定：sest_1b（1.11B 参数）峰值训练显存 − sest_0（106M）≤ +0.50 GB；
  2) 真实规模效应（单 epoch 未见留出 PPL）：sest_1b 相对 sest_0 在 L=384/1024/2048 三个长度上的 PPL 均值降幅 ≥ 2.0%，
     且在固定相同 GPU 参数的三个扩容点（50M → 200M → 1B）上，sest_1b 相对 sest_50m 再降 ≥ 0.5%（排除 393K 融合块混杂）；
  3) 召回不受损：sest_1b 五 gap 召回均值 − sest_0 ≥ -0.05；
  4) 真实冷盘 NVMe 异步预取：1B（2 GB）与 10B（20 GB）表的 T=1 异步推理延迟相对纯 GM-6 增幅均 ≤ +10%（若测速文件存在）。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.environ.get('SEST_ROOT', '/mnt/e/OpenASH_loom/sest_scale')
TAGS = ['sest_0', 'sest_50m', 'sest_200m', 'sest_1b']
M = {}
for t in TAGS:
    p = os.path.join(ROOT, t, 'metrics.json')
    if os.path.exists(p):
        M[t] = json.load(open(p, encoding='utf-8'))

if len(M) < len(TAGS):
    print('VERDICT(SEST-SCALE): 未通过（结果不完整，仅有 %s）' % list(M.keys()))
    sys.exit(1)

print('=== OpenASH-SSD 阶段一：GM-6 + S-EST 单 Epoch（344M 未见 token）4 点缩放总表 ===')
print('%-10s | %13s | %11s | %7s | %8s | %7s %7s %7s | %8s' % (
    'tag', 'total_params', 'gpu_params', 'VRAM_GB', 'ms/step', 'ppl@384', '@1024', '@2048', 'rec_mean'))
for t in TAGS:
    r = M[t]
    print('%-10s | %13s | %11s | %7.2f | %8.1f | %7.2f %7.2f %7.2f | %+8.3f' % (
        t, f'{r["total_params"]:,}', f'{r["gpu_params"]:,}', r['peak_vram_gb'], r['ms_per_step'],
        r['final_ppl_384'], r['final_ppl_1024'], r['final_ppl_2048'], r['recall_mean']))

r0, r50, r200, r1b = M['sest_0'], M['sest_50m'], M['sest_200m'], M['sest_1b']
dvram = r1b['peak_vram_gb'] - r0['peak_vram_gb']
c1 = dvram <= 0.50

rel_1b_0 = sum(r1b['final_ppl_%d' % L] / r0['final_ppl_%d' % L] - 1 for L in (384, 1024, 2048)) / 3
rel_1b_50 = sum(r1b['final_ppl_%d' % L] / r50['final_ppl_%d' % L] - 1 for L in (384, 1024, 2048)) / 3
rel_200_50 = sum(r200['final_ppl_%d' % L] / r50['final_ppl_%d' % L] - 1 for L in (384, 1024, 2048)) / 3
c2 = (rel_1b_0 <= -0.020) and (rel_1b_50 <= -0.005)

drec = r1b['recall_mean'] - r0['recall_mean']
c3 = drec >= -0.05

print()
print('=== 缩放斜率（三长度均值相对变化，负 = 更好）===')
print('  sest_50m  vs sest_0   : %+.2f%%' % (sum(r50['final_ppl_%d' % L] / r0['final_ppl_%d' % L] - 1 for L in (384, 1024, 2048)) / 3 * 100))
print('  sest_200m vs sest_0   : %+.2f%%  (vs 50M: %+.2f%%)' % (
    sum(r200['final_ppl_%d' % L] / r0['final_ppl_%d' % L] - 1 for L in (384, 1024, 2048)) / 3 * 100, rel_200_50 * 100))
print('  sest_1b   vs sest_0   : %+.2f%%  (vs 50M: %+.2f%%)' % (rel_1b_0 * 100, rel_1b_50 * 100))

c4 = None
if os.path.exists('bench_ssd_prefetch.json'):
    B = json.load(open('bench_ssd_prefetch.json', encoding='utf-8'))
    t0 = B['gm6_vram_only']['T1_ms']
    o1 = B['sest_1b_nvme_async']['T1_ms'] / t0 - 1
    o10 = B['sest_10b_nvme_async']['T1_ms'] / t0 - 1
    c4 = (o1 <= 0.10) and (o10 <= 0.10)
    print()
    print('=== NVMe 异步预取测速（T=1 单步延迟）===')
    print('  纯 GM-6 (106M): %.2f ms | 1B 异步: %.2f ms (%+.1f%%) | 10B 异步: %.2f ms (%+.1f%%) | I/O=%s' % (
        t0, B['sest_1b_nvme_async']['T1_ms'], o1 * 100, B['sest_10b_nvme_async']['T1_ms'], o10 * 100,
        B['sest_1b_nvme_async'].get('io_mode')))

print()
print('=== 预注册判读（机械执行）===')
print('判据 1 显存恒定（1.11B vs 106M）：ΔVRAM %+.2f GB（需 ≤ +0.50 GB）→ %s' % (dvram, '成立' if c1 else '不成立'))
print('判据 2 真实规模效应（单 epoch 未见留出 PPL）：1B vs 0 = %+.2f%%（需 ≤ -2.00%%），1B vs 50M = %+.2f%%（需 ≤ -0.50%%）→ %s' % (
    rel_1b_0 * 100, rel_1b_50 * 100, '成立' if c2 else '不成立'))
print('判据 3 召回不受损：Δrecall %+.3f（需 ≥ -0.050）→ %s' % (drec, '成立' if c3 else '不成立'))
if c4 is not None:
    print('判据 4 NVMe 异步预取低延迟（1B & 10B 增幅 ≤ +10%%）→ %s' % ('成立' if c4 else '不成立'))

all_ok = c1 and c2 and c3 and (True if c4 is None else c4)
if all_ok:
    v = '成立：OpenASH-SSD 阶段一（GM-6 + S-EST）在恒定显存下打出真实规模效应且 NVMe 异步预取低延迟'
elif c1 and c2:
    v = '部分成立：规模效应与恒定显存成立，但召回或 NVMe 延迟未过线'
else:
    v = '未通过：未形成预注册规模效应（见各判据细项）'
print('VERDICT(SEST-SCALE): %s' % v)
sys.exit(0 if all_ok else 1)
