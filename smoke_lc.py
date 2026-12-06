# -*- coding: utf-8 -*-
"""smoke_lc.py — LC-1 长序列续训的发射前冒烟（GPU 空闲时约 2 分钟；须设 OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1，与链一致）
   1. 两个训练脚本的采样器约定（Generator(device='cpu') 与 Generator()）在同一种子下给出同一批窗口起点
   2. dmk：父模型权重严格加载；窗长 2048 上走两步完整训练步，参数全部有限
   3. GDN：同上
"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from baseline_fla import build_gdn, FlaLMWrapper  # noqa: E402
from ckpt_guard import assert_zip_integrity       # noqa: E402
from train_ab import build                        # noqa: E402

ROOT = '/mnt/e/OpenASH_loom'
STEPS, BS, LEN, SEED = 8139, 6, 2048, 777
ok = True

ga = torch.Generator(device='cpu').manual_seed(SEED)      # train_ab.py 的写法
gb = torch.Generator().manual_seed(SEED)                  # train_gdn160k.py 的写法
same = all(torch.equal(torch.randint(0, 300_000_000, (BS,), generator=ga),
                       torch.randint(0, 300_000_000, (BS,), generator=gb)) for _ in range(2000))
print('1) span sampler identity (two generator conventions, seed %d, 2000 draws of %d starts): %s' % (SEED, BS, same))
print('   stage size: %d steps x bs %d x %d tokens = %d tokens per model' % (STEPS, BS, LEN, STEPS * BS * LEN))
ok &= same


def two_steps(name, m, path, label):
    global ok
    assert_zip_integrity(path, label)
    r = m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    print('%s) %s weights loaded strict: missing=%d unexpected=%d' % (name, label, len(r.missing_keys), len(r.unexpected_keys)))
    ok &= (not r.missing_keys and not r.unexpected_keys)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-5, betas=(0.9, 0.95), weight_decay=0.01)
    torch.manual_seed(2024)
    x = torch.randint(1, 6000, (2, LEN), device='cuda')
    y = torch.randint(1, 6000, (2, LEN), device='cuda')
    losses = []
    for _ in range(2):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = m.forward_loss(x, y, fused_ce=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    fin = all(torch.isfinite(p).all().item() for p in m.parameters())
    gfin = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in m.parameters())
    print('   2 steps @ T=%d bs=2: loss %s | params finite: %s | grads finite: %s | peak %.1f GB' % (
        LEN, ['%.3f' % v for v in losses], fin, gfin, torch.cuda.max_memory_allocated() / 1e9))
    ok &= fin and gfin and all(v == v for v in losses)


torch.manual_seed(2024)
two_steps('2', build('v53dmk').to('cuda'), ROOT + '/full_v53dmk_160k/model.pt', 'dmk@160k')
torch.cuda.empty_cache()
torch.manual_seed(2024)
two_steps('3', FlaLMWrapper(build_gdn()).to('cuda'), ROOT + '/full_gdn_320k/model.pt', 'GDN@320k')
print('LC SMOKE', 'DONE' if ok else 'FAILED')
