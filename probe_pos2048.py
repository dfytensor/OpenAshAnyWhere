# -*- coding: utf-8 -*-
"""probe_pos2048.py — L=2048 上的逐位置损失（NOPE-1 的长长度判据用；bench 的 C_pos 只看 L=384）。
   留出的验证切片 20 万 token、不重叠窗口（与 diag_pos_ablate.py 同一片、同一取窗方式），位置按 128 个一桶分 16 桶。
   要评的模型由环境变量 BENCH_KEYS 指定；评测不开任何加速开关。输出写 pos2048_results.json：
     {key: {'buckets': [16 个桶的平均 CE], 'overall': ppl, 'near': ppl（位置 0–383）, 'far': ppl（位置 1024–2047）}}
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ckpt_guard import assert_zip_integrity                   # noqa: E402
from fastdata import load_stream                                # noqa: E402
from train_ab import build                                      # noqa: E402

DEV = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True
AC = torch.autocast('cuda', dtype=torch.bfloat16)
ROOT = '/mnt/e/OpenASH_loom'
ARCH_OF = {'full_v53dmn_80k': 'v53dmn', 'full_v53dmk_80k_g3': 'v53dmk', 'full_v53dmk_80k': 'v53dmk', 'full_gdn_160k': 'gdn',
           'full_v53dx_80k': 'v53dx', 'full_v53dy_80k': 'v53dy',
           # FAIR-1（2026-12-08）：公平配方对局
           'full_v53dy_160k': 'v53dy', 'full_v53dx_160k': 'v53dx', 'full_v53dmn_160k': 'v53dmn', 'full_v53dmk_160k': 'v53dmk',
           'full_gdn_bs32_160k': 'gdn', 'full_gdn_320k': 'gdn',
           # SM-1（2026-12-09）：侧记忆升级与其对照臂，80k
           'full_v53dz_80k': 'v53dz', 'full_v53zc_80k': 'v53zc',
            # GM-3R（2026-12-10）：GM-3 的复现种子（同一 arch gdnm3，初始化种子 2025），160k
            'full_gdnm3_s2_160k': 'gdnm3',
            # SM-2（2026-12-09）：更小的侧记忆升级与其对照臂，80k
            'full_v53dw_80k': 'v53dw', 'full_v53zd_80k': 'v53zd',
           # dyR（2026-12-11）：dy 的复现种子（同一 arch v53dy，初始化种子 2025），80k；dyi：dy + MEM 键里身份段占一半能量
           'full_v53dy_s2_80k': 'v53dy', 'full_v53dyi_80k': 'v53dyi',
           'full_v53dy_s2_80k': 'v53dy', 'full_v53dye_80k': 'v53dye',
           'full_v53dye2_80k': 'v53dye2',
           'full_v53dye3_80k': 'v53dye3',
           'full_v53dy_s2_80k': 'v53dy', 'full_v53dy4_80k': 'v53dy4',
           # GM-1 / GM-2（2026-12-08/09）：官方 GDN 主干 + MEM 头旁路
           'full_gdnm_160k': 'gdnm', 'full_gdnm2_160k': 'gdnm2', 'full_gdnm3_160k': 'gdnm3',
           # GM-4（2026-12-11）：gdnm3 + MEM 键里身份段的能量占比 0.35（arch gdnm4），160k
           'full_gdnm4_160k': 'gdnm4',
           # GM-5（2026-12-12）：GDN 主干 + 带精确标签校验的双头 EST（arch gdnm5），160k
           'full_gdnm5_160k': 'gdnm5',
           # GM-6（2026-12-13）：GDN 主干 + 输出端 EST-PTR（arch gdnm6），160k；GM-6R 为复现种子 2025
           'full_gdnm6_160k': 'gdnm6',
           'full_gdnm6_s2_160k': 'gdnm6'}
KEYS = [k.strip() for k in os.environ.get('BENCH_KEYS', '').split(',') if k.strip()]
assert KEYS, 'BENCH_KEYS is required'
stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')
if stream.device.type != 'cpu':
    stream = stream.cpu()
val = stream[-200_000:]
del stream
L, BL = 2048, 128
starts = list(range(0, val.shape[0] - L - 1, L + 1))
wins = [val[i:i + L + 1] for i in starts]
print('L=%d windows=%d（不重叠；训练从未用过这 20 万 token）' % (L, len(wins)))


@torch.no_grad()
def pos_ce(m, bs=6):
    tot = torch.zeros(L, device=DEV, dtype=torch.float64)
    for s in range(0, len(wins), bs):
        win = torch.stack(wins[s:s + bs]).to(DEV)
        with AC:
            logits, _ = m(win[:, :-1])
        lp = torch.log_softmax(logits.float(), -1)
        ce = -lp.gather(-1, win[:, 1:, None]).squeeze(-1)
        tot += ce.double().sum(0)
        del logits, lp, ce
    return (tot / len(wins)).cpu()


out = {}
for key in KEYS:
    arch = ARCH_OF[key]
    torch.manual_seed(2024)
    m = build(arch)
    cands = ['%s/%s/model.pt' % (ROOT, key), '/mnt/f/OpenASH2605/%s/model.pt' % key]   # 与 bench 相同：先 E: 盘，再 F: 盘的旧位置
    path = next((c for c in cands if os.path.exists(c)), cands[0])
    assert_zip_integrity(path, key)
    ret = m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
    assert not ret.missing_keys and not ret.unexpected_keys, (key, ret)
    m.eval().to(DEV)
    c = pos_ce(m)
    buckets = [c[i * BL:(i + 1) * BL].mean().item() for i in range(L // BL)]
    rec = {'buckets': buckets, 'overall': math.exp(c.mean().item()), 'near': math.exp(c[:384].mean().item()),
           'far': math.exp(c[1024:].mean().item()), 'params': sum(p.numel() for p in m.parameters())}
    out[key] = rec
    print('%-24s params %11d | overall %.3f | 位置 0–383 %.3f | 1024–2047 %.3f | 逐桶（每 128）: %s' % (
        key, rec['params'], rec['overall'], rec['near'], rec['far'], ' '.join('%.3f' % b for b in buckets)), flush=True)
    del m
    torch.cuda.empty_cache()
json.dump(out, open('/mnt/f/OpenASH2605/pos2048_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('PROBE POS2048 DONE')
