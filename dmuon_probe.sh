#!/bin/bash
# dmuon_probe.sh — DMuon 在 WSL 训练栈里的可用性探测（不训练）：
#   ① 能否直接导入（不装包，只加 sys.path）；NS backend 走哪条 kernel
#   ② v53dmp 的参数按"是否 2D 矩阵"分组统计（定 Muon / AdamW 路由）
#   ③ NS 函数在 GPU 上对一个 2304×768 矩阵的耗时与输出性质（正交性）
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF' 2>&1 | grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /"
import sys, time
sys.path.insert(0, '/mnt/f/夸克/dmuon-main/dmuon-main')
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
t0 = time.time()
import torch
import dmuon
print('import dmuon OK in %.1fs | version %s | torch %s' % (time.time() - t0, dmuon.__version__, torch.__version__))
print('ns backend:', dmuon.get_ns_backend())
print('backend status:', {k: v for k, v in dmuon.get_backend_status().items() if 'avail' in k or 'built' in k or 'has' in k.lower()})

from train_ab import build
torch.manual_seed(2024)
m = build('v53dmp')
rows = [(n, tuple(p.shape), p.numel()) for n, p in m.named_parameters() if p.ndim >= 2]
mat = [r for r in rows if r[1] and len(r[1]) == 2]
emb_like = [r for r in mat if any(k in r[0] for k in ('state_em', 'state_pos_em', 'head_score', 'em.'))]
print('2D params: %d | embedding/codebook/head-like: %d (%s params)' % (len(mat), len(emb_like), '{:,}'.format(sum(r[2] for r in emb_like))))
import collections
by = collections.Counter()
for n, s, k in mat:
    if any(x in n for x in ('state_em', 'state_pos_em', 'head_score', 'em.')):
        continue
    key = n.split('.')[-3] if '.ffn.' not in n else 'ffn.' + n.split('.')[-2]
    by[(n.split('.')[-1] if '.ffn.' not in n else 'ffn.' + n.split('.')[-1], s)] += k
print('candidate Muon (2D, not embedding-like): %d params, %s elements' % (sum(1 for n, s, k in mat if not any(x in n for x in ('state_em','state_pos_em','head_score','em.'))), '{:,}'.format(sum(k for n, s, k in mat if not any(x in n for x in ('state_em','state_pos_em','head_score','em.'))))))
for (leaf, s), k in sorted(by.items(), key=lambda x: -x[1])[:16]:
    print('   %-12s %-14s per-layer numel %9s' % (leaf, str(s), '{:,}'.format(k)))

# ③ NS kernel timing / orthogonality on the largest matrix shape
dev = 'cuda'
ns = dmuon.NewtonSchulz(backend='gram')
G = torch.randn(2304, 768, device=dev)
for _ in range(3):
    O = ns.local(G, 5)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(20):
    O = ns.local(G, 5)
torch.cuda.synchronize()
dt = (time.time() - t0) / 20 * 1e3
S = O.float() @ O.float().T
sv = torch.linalg.svdvals(O.float())
print('gram NS on 2304x768: %.3f ms/call | out dtype %s | singular values max %.4f min %.4f (orthogonal => all ~1; max*sqrt(max(m,n)) = %.3f)' % (
    dt, O.dtype, sv.max().item(), sv.min().item(), sv.max().item() * (2304 ** 0.5)))
nsd = dmuon.NewtonSchulz(backend='direct')
O2 = nsd.local(G, 5)
sv2 = torch.linalg.svdvals(O2.float())
print('direct NS on 2304x768: singular values max %.4f min %.4f' % (sv2.max().item(), sv2.min().item()))
EOF
