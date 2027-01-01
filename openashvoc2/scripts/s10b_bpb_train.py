# -*- coding: utf-8 -*-
"""s10b_bpb_train.py — BPB 对照实验的训练器：固定模型结构、数据（s10a 的 token 流）、步数，只换分词器。

在 openashvoc2\\.venv_bpb 里跑（CPU 版 torch + numpy；不需要分词器本身，只读 data/bpb/ 下的 token 文件）：
    .venv_bpb\\Scripts\\python.exe -X utf8 scripts\\s10b_bpb_train.py --tok voc2_u16_ml --seed 1 --steps 3000 --threads 7
GPU（结果目录用 --out 和 CPU 的分开，两条路径的数值不完全相同）：
    python scripts\\s10b_bpb_train.py --tok voc2_u16_ml --seed 1 --steps 3052 --device cuda --fp16 --loss-chunk 128   # fp16 autocast + 损失缩放（Turing 等）
    python scripts\\s10b_bpb_train.py ... --device cuda --bf16                                                                      # bf16 autocast（Ampere 及以后）

模型：标准 pre-norm Transformer（RMSNorm + RoPE + SwiGLU，causal attention），输入 embedding 与输出头不共享。
主干（非 embedding 参数）对每个分词器都逐位相同：同一个种子下先建主干再建 embedding / 输出头。
embedding + 输出头占 V·d·2，随词表大小变化——这是分词器选择的一部分，如实计入参数量。
训练：AdamW(0.9, 0.95)，warmup + 余弦退火，梯度裁 1.0，fp32。每个 step 的 token 数相同（= 同样的步数、同样的 batch），
所以各分词器"训练 token 数"相同（算力近似相同，差别只在输出头 V·d 的矩阵乘）；因为每个 token 覆盖的字节数不同，
"看过的字节数"不同——日志里两者都记，报表（s10c）按"同 token 数"和"同字节数"两种口径都能比。
输出头很大（V 最大 20 万），交叉熵按块算、逐块回传，显存 / 内存峰值只与块大小有关。
评测口径与仓库 eval_bpb.py 相同：每篇文档单独前向、不计第一个 token，BPB = ΣNLL / (Σ字节 × ln2)。
长文档按 ctx 切块，后续块带 64 个 token 的上文（不计分）。
输出：<out>/<tok>_s<seed>/log.jsonl（每个评测点一行）、final.json、ckpt.pt（可 --resume）。
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BPB = os.path.join(ROOT, 'data', 'bpb')
LN2 = math.log(2)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope_tables(ctx, hd, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
    t = torch.arange(ctx).float()
    f = torch.outer(t, inv)                       # ctx, hd/2
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, hd)；前后两半旋转（GPT-NeoX 式）。乘加在 fp32 里做，结果转回 x 的类型
    （fp16 / bf16 autocast 下 q、k、v 是低精度，而 cos / sin 表是 fp32；混合类型 scaled_dot_product_attention 不收）。"""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h].float(), x[..., h:].float()
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out if out.dtype == x.dtype else out.to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.nh, self.hd = heads, d // heads
        hidden = int(8 * d / 3 / 64 + 0.999) * 64
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.hidden = hidden

    def forward(self, x, cos, sin):
        B, T, d = x.shape
        cs, sn = cos[:T][None, None], sin[:T][None, None]          # (1, 1, T, hd/2)
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q = apply_rope(qkv[0], cs, sn)
        k = apply_rope(qkv[1], cs, sn)
        y = F.scaled_dot_product_attention(q, k, qkv[2], is_causal=True)     # B, H, T, hd
        x = x + self.o(y.transpose(1, 2).reshape(B, T, d))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class LM(nn.Module):
    def __init__(self, V, d=256, layers=6, heads=8):
        super().__init__()
        # 先建主干、后建 embedding / 输出头：同一个种子下，所有分词器的主干初始化逐位相同
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.nf = RMSNorm(d)
        self.emb = nn.Embedding(V, d)
        self.head = nn.Linear(d, V, bias=False)
        self.d = d

    def forward(self, idx, cos, sin):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.nf(x)

    def n_backbone(self):
        return sum(p.numel() for p in self.blocks.parameters()) + self.nf.w.numel()


def backbone_hash(m):
    h = hashlib.sha256()
    for p in list(m.blocks.parameters()) + [m.nf.w]:
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def chunked_ce_loss(head, h, y, chunk, ac=None, scaler=None, ce_fp16=False):
    """大词表的交叉熵：h (N, d) 逐块过输出头并立刻回传（内存峰值 = chunk × V），再把梯度传回主干。返回 ΣNLL。
    scaler 是 fp16 的 GradScaler：每块损失先 scaler.scale() 再回传（scale 张量也是在第一次 scale() 时才建立），
    统计量最后统一除回去；fp32 时传 None。
    ce_fp16（只在 fp16 的 GPU 路径上用）：交叉熵直接吃 fp16 的 logits，不先整体拷一份 fp32 的 —— 省一份 logits 的显存和带宽，
    这样每块可以放大到 512–1024 行（输出头的矩阵乘和权重梯度的累加都更划算）。log_softmax 内部用 fp32 累加，
    回传的梯度幅值等于损失缩放系数，所以 fp16 路径的缩放系数固定在 2^14（见 main）。"""
    N = h.shape[0]
    hs = h.detach().requires_grad_(True)
    total = torch.zeros((), dtype=torch.float32, device=h.device)
    ac = contextlib.nullcontext() if ac is None else ac
    for i in range(0, N, chunk):
        with ac:
            lg = head(hs[i:i + chunk])
        if ce_fp16:
            l = F.cross_entropy(lg, y[i:i + chunk], reduction='sum').float()
        else:
            l = F.cross_entropy(lg.float(), y[i:i + chunk], reduction='sum')
        if scaler is not None:
            l = scaler.scale(l)
        l.backward()
        total += l.detach()
    h.backward(gradient=hs.grad)
    return total / scaler.get_scale() if scaler is not None else total


@torch.no_grad()
def eval_group(model, ids, lens, by, ctx, ov, cos, sin, max_rows, max_tokens, loss_chunk, dev=None, ac=None, cls_t=None, tacc=None):
    """一组文档的 ΣNLL、计分 token 数、字节数。每篇单独评分：输入位置 0..L-2 各计一次（第一个 token 只作输入、不作目标，与 eval_bpb.py 相同）。
    长文档分窗：窗口是连续的输入片段 [a, e)，计分 [s, e-1)（窗口最后一个输入的目标在窗外，留给下一窗）；
    后续窗口从 e-1-ov 起带 ov 个上文。窗口按长度排序后成批，右侧补零（causal 下不影响前面的位置）。
    cls_t / tacc（可选，诊断用）：cls_t[id] = token 类型（0 头部 / 1 ts / 2 te / 3 rs / 4 rc / 5 re），
    每个评测点的 ΣNLL 和个数按类型累加到 tacc[0] / tacc[1]（6 个元素的张量）；不算它们时结果完全相同。"""
    dev = torch.device('cpu') if dev is None else dev
    ac = contextlib.nullcontext() if ac is None else ac
    off = 0
    chunks = []                                           # (起始下标, 输入长度, 第一个计分的输入位置)
    for L in lens:
        if L >= 2:
            s = 0
            while s < L - 1:
                a = 0 if s == 0 else max(0, s - ov)
                e = int(min(L, a + ctx))
                chunks.append((off + a, e - a, s - a))
                s = e - 1
        off += L
    chunks.sort(key=lambda c: c[1])
    nll, ntok, i = 0.0, 0, 0
    while i < len(chunks):
        batch = []
        while i < len(chunks) and len(batch) < max_rows and ((len(batch) + 1) * chunks[i][1] <= max_tokens or not batch):
            batch.append(chunks[i])
            i += 1
        T = max(c[1] for c in batch)
        x = np.zeros((len(batch), T), dtype=np.int64)
        tgt = np.full((len(batch), T - 1), -100, dtype=np.int64)      # tgt[r, j]：输入位置 j 的目标
        for r, (st, n_in, s0) in enumerate(batch):
            x[r, :n_in] = ids[st:st + n_in]
            tgt[r, s0:n_in - 1] = ids[st + s0 + 1:st + n_in]
            ntok += n_in - 1 - s0
        with ac:
            h = model(torch.from_numpy(x).to(dev), cos, sin)[:, :-1].reshape(-1, model.d)
        h = h.float()
        yt = torch.from_numpy(tgt.reshape(-1)).to(dev)
        for j in range(0, h.shape[0], loss_chunk):
            with ac:
                lg = model.head(h[j:j + loss_chunk])
            if cls_t is None:
                nll += F.cross_entropy(lg.float(), yt[j:j + loss_chunk], reduction='sum', ignore_index=-100).item()
            else:
                yc = yt[j:j + loss_chunk]
                vec = F.cross_entropy(lg.float(), yc, reduction='none', ignore_index=-100)     # 不计分的位置为 0
                kk = cls_t[yc.clamp(min=0)]
                tacc[0].scatter_add_(0, kk, vec)
                tacc[1].scatter_add_(0, kk, (yc != -100).to(vec.dtype))
                nll += vec.sum().item()
    return nll, ntok, int(by.sum())


def load_eval(key):
    z = np.load(os.path.join(BPB, 'eval_%s.npz' % key))
    groups = sorted(k[:-5] for k in z.files if k.endswith('__ids'))
    return [(g, z[g + '__ids'], z[g + '__lens'], z[g + '__bytes']) for g in groups]


def flops_per_token(V, d, layers, hidden):
    """前向 + 反向 ≈ 3 × 前向；返回 FLOPs / token（训练）。"""
    fwd = 2 * (V * d + layers * (4 * d * d + 3 * d * hidden) + 2 * d * d)   # 头 + 每层 qkv/o + swiglu + lm 残差（忽略 norm/attention 分数）
    return 3 * fwd


def bench(a):
    """吞吐基准：随机 token、真实的训练 step（前向 + 分块交叉熵 + 反传 + AdamW）。"""
    torch.manual_seed(a.seed)
    model = LM(a.bench_v, a.d, a.layers, a.heads)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), foreach=True)
    cos, sin = rope_tables(a.ctx, a.d // a.heads)
    hidden = model.blocks[0].hidden
    fpt = flops_per_token(a.bench_v, a.d, a.layers, hidden)
    chunk = a.loss_chunk if a.bench_v <= 70000 else a.loss_chunk // 2
    x = torch.randint(0, a.bench_v, (a.batch, a.ctx))
    y = x[:, 1:].reshape(-1)
    ts = []
    for i in range(16):
        t0 = time.time()
        h = model(x, cos, sin)[:, :-1].reshape(-1, a.d)
        loss = chunked_ce_loss(model.head, h, y, chunk)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if i >= 6:
            ts.append(time.time() - t0)
    dt = sum(ts) / len(ts)
    print('BENCH V=%-7d threads=%-2d  %.0f ms/step  %.0f tok/s  (%.1f GFLOP/step -> %.0f GFLOPS)  params %.2fM (backbone %.2fM)' % (
        a.bench_v, a.threads, dt * 1e3, a.batch * a.ctx / dt, fpt * a.batch * a.ctx / 1e9, fpt * a.batch * a.ctx / dt / 1e9,
        sum(p.numel() for p in model.parameters()) / 1e6, model.n_backbone() / 1e6), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tok', required=True, help='s10a 的分词器 key，如 voc2_u16_ml')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--ctx', type=int, default=512)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--threads', type=int, default=7)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'bpb', 'runs'))
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--eval-steps', default='', help='逗号分隔的额外评测步（如 60,120）；默认按 --eval-every')
    ap.add_argument('--loss-chunk', type=int, default=2048)
    ap.add_argument('--save-every', type=int, default=250)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--device', default='cpu', help='cuda 时在 GPU 上训练；结果目录请用 --out 与 CPU 的分开（两条路径的数值不完全相同）')
    ap.add_argument('--bf16', action='store_true', help='GPU 上主干和输出头用 bf16 autocast，交叉熵仍是 fp32（需要 Ampere 及以后）')
    ap.add_argument('--fp16', action='store_true', help='GPU 上主干和输出头用 fp16 autocast + 损失缩放（GradScaler），交叉熵仍是 fp32；Turing 这类没有 bf16 的卡用')
    ap.add_argument('--accum', type=int, default=1, help='每个 step 的 batch 切成几个 micro-batch 累加梯度（显存放不下整个 batch 的激活时用）')
    ap.add_argument('--type-bounds', default='', help='诊断：按 token 类型分别统计评测点的 ΣNLL。填 OpenASHVoc2 产物的 S,H,a,b'
                    '（见 artifacts/<profile>/meta.json），id 依次是 头部 / ts / te / rs / rc / re；BPE 等没有数位码的分词器不用填')
    ap.add_argument('--keep-final', action='store_true', help='训练结束后把最终权重另存为 final.pt（ckpt.pt 仍按原样删除；供事后诊断用）')
    ap.add_argument('--stop-ref', default='', help='提前停止：参照 run 目录（里面有 log.jsonl）。从 --stop-after 步起，本 run 的 bpbset 连续 --stop-hits 个'
                    '评测点都比参照同一步的值高出 --stop-margin 以上，就判定"被超过"，写好 final.json（含 stopped 字段）后正常退出')
    ap.add_argument('--stop-after', type=int, default=500)
    ap.add_argument('--stop-margin', type=float, default=0.05)
    ap.add_argument('--stop-hits', type=int, default=2)
    ap.add_argument('--bench', action='store_true', help='不读数据：随机 token 跑 14 步测吞吐（配 --bench-v）')
    ap.add_argument('--bench-v', type=int, default=23005)
    ap.add_argument('--cpus', default='', help='把进程钉在这些逻辑处理器上（如 0,1,2,3）；需要 psutil。多个进程各钉一组，比一个大进程快得多')
    a = ap.parse_args()
    if a.cpus:
        import psutil
        psutil.Process().cpu_affinity([int(x) for x in a.cpus.split(',') if x.strip() != ''])
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(a.seed)

    if a.bench:
        bench(a)
        return
    meta = json.load(open(os.path.join(BPB, 'meta_%s.json' % a.tok), encoding='utf-8'))
    V = int(meta['vocab'])
    run_dir = os.path.join(a.out, '%s_s%d' % (a.tok, a.seed))
    os.makedirs(run_dir, exist_ok=True)

    model = LM(V, a.d, a.layers, a.heads)
    bhash = backbone_hash(model)
    n_params = sum(p.numel() for p in model.parameters())
    n_back = model.n_backbone()
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and (n.startswith('blocks.') or n == 'head.weight')]
    nodecay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and (n.startswith('blocks.') or n == 'head.weight'))]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, foreach=True)
    cos, sin = rope_tables(a.ctx, a.d // a.heads)
    dev = torch.device(a.device)                      # CPU 上下面这些 .to() 都是空操作，数值与随机数消耗不变
    if dev.type != 'cpu':
        model.to(dev)
        cos, sin = cos.to(dev), sin.to(dev)
    if dev.type == 'cuda' and a.bf16:
        autocast = lambda: torch.autocast('cuda', dtype=torch.bfloat16)   # noqa: E731
    elif dev.type == 'cuda' and a.fp16:
        autocast = lambda: torch.autocast('cuda', dtype=torch.float16)    # noqa: E731
    else:
        autocast = contextlib.nullcontext
    amp = a.fp16 and dev.type == 'cuda'                  # fp16 autocast + 损失缩放
    # 缩放系数固定在 2^14（不自动增长）：ce_fp16 的回传里有 fp16 的梯度，幅值等于这个系数，不能超过 fp16 的范围
    if hasattr(torch.amp, 'GradScaler'):                                   # torch >= 2.3；2.2 里只有 torch.cuda.amp.GradScaler
        scaler = torch.amp.GradScaler('cuda', enabled=amp, init_scale=2 ** 14, growth_interval=10 ** 9)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=2 ** 14, growth_interval=10 ** 9)
    hidden = model.blocks[0].hidden
    fpt = flops_per_token(V, a.d, a.layers, hidden)

    groups = load_eval(a.tok)
    tokens = np.memmap(os.path.join(BPB, 'train_%s.npy' % a.tok), dtype=np.uint32, mode='r')
    n_seq = len(tokens) // a.ctx
    bytes_per_token = meta['train_bytes'] / meta['train_tokens']
    loss_chunk = (a.loss_chunk if V <= 70000 else a.loss_chunk // 2) * (8 if dev.type != 'cpu' else 1)
    cls_t = tacc = None                                # 诊断：按 token 类型（头部 / ts / te / rs / rc / re）分别累计评测点的 ΣNLL
    if a.type_bounds:
        S_, H_, a_, b_ = [int(x) for x in a.type_bounds.split(',')]
        assert S_ + H_ + 2 * a_ + 3 * b_ == V, 'type bounds do not add up to V: %s vs %d' % (a.type_bounds, V)
        cls = np.zeros(V, np.int64)
        base = S_ + H_
        cls[base:base + a_] = 1
        cls[base + a_:base + 2 * a_] = 2
        cls[base + 2 * a_:base + 2 * a_ + b_] = 3
        cls[base + 2 * a_ + b_:base + 2 * a_ + 2 * b_] = 4
        cls[base + 2 * a_ + 2 * b_:V] = 5
        cls_t = torch.from_numpy(cls).to(dev)
        tacc = [torch.zeros(6, device=dev), torch.zeros(6, device=dev)]
    eval_steps = sorted(set(int(x) for x in a.eval_steps.split(',') if x.strip()) | set(range(a.eval_every, a.steps + 1, a.eval_every)) | {a.steps})
    eval_steps = [s for s in eval_steps if s <= a.steps]

    cfg = {'tok': a.tok, 'desc': meta['desc'], 'vocab': V, 'seed': a.seed, 'steps': a.steps, 'batch': a.batch, 'ctx': a.ctx, 'd': a.d,
           'layers': a.layers, 'heads': a.heads, 'lr': a.lr, 'threads': a.threads, 'params': n_params, 'backbone_params': n_back,
           'backbone_init_sha': bhash, 'bytes_per_token_train': bytes_per_token, 'train_tokens_available': int(len(tokens)),
           'flops_per_token_train': fpt, 'torch': torch.__version__, 'device': a.device, 'bf16': bool(a.bf16), 'fp16': bool(a.fp16), 'accum': a.accum,
           'type_bounds': a.type_bounds or None, 'stop_ref': a.stop_ref or None,
           'lossless_bpbset': meta.get('lossless_bpbset'),
           'eval_groups': {g: {'docs': int(len(l)), 'tokens': int(l.sum()), 'bytes': int(b.sum())} for g, _, l, b in groups}}
    log_path = os.path.join(run_dir, 'log.jsonl')
    rng = np.random.default_rng(a.seed)

    state = {'epoch': 0, 'pos': 0, 'perm': None}
    step = 0
    if a.resume and os.path.exists(os.path.join(run_dir, 'ckpt.pt')):
        ck = torch.load(os.path.join(run_dir, 'ckpt.pt'), map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step, state['epoch'], state['pos'] = ck['step'], ck['epoch'], ck['pos']
        state['perm'] = ck['perm']
        rng.bit_generator.state = ck['rng']
        print('resume from step %d' % step, flush=True)
    json.dump(cfg, open(os.path.join(run_dir, 'final.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    def batches():
        """按（每个 epoch 重新洗牌的）固定顺序产出 batch；所有分词器用同样的种子 → 序列顺序的随机性一致。"""
        while True:
            if state['perm'] is None or state['pos'] == 0:
                state['perm'] = rng.permutation(n_seq)
            p = state['perm']
            while state['pos'] + a.batch <= n_seq:
                idx = p[state['pos']:state['pos'] + a.batch]
                state['pos'] += a.batch
                x = np.stack([tokens[j * a.ctx:(j + 1) * a.ctx] for j in idx]).astype(np.int64)
                yield torch.from_numpy(x)
            state['epoch'] += 1
            state['pos'] = 0

    it = batches()
    warmup = max(50, int(0.03 * a.steps))

    def lr_at(s):
        if s < warmup:
            return a.lr * (s + 1) / warmup
        p = (s - warmup) / max(1, a.steps - warmup)
        return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    run_loss, run_n = 0.0, 0
    # 提前停止（--stop-ref）：参照 run 的 bpbset 曲线，按步线性插值；本 run 连续几个评测点落后参照一定幅度就停
    ref_pts = []
    if a.stop_ref:
        for line in open(os.path.join(a.stop_ref, 'log.jsonl'), encoding='utf-8'):
            if line.strip():
                r_ = json.loads(line)
                ref_pts.append((int(r_['step']), float(r_['bpbset'])))
        assert ref_pts, 'empty reference log: %s' % a.stop_ref

    def ref_at(s):
        if s <= ref_pts[0][0]:
            return ref_pts[0][1]
        for (s0, v0), (s1, v1) in zip(ref_pts, ref_pts[1:]):
            if s0 <= s <= s1:
                return v0 + (v1 - v0) * (s - s0) / max(1, s1 - s0)
        return ref_pts[-1][1]

    behind, stopped = 0, None
    t_start = time.time()
    t_last = t_start
    steps_done = step
    print('train %s seed %d | V %d | params %.2fM (backbone %.2fM, sha %s) | %d steps × %d tokens | threads %d' % (
        a.tok, a.seed, V, n_params / 1e6, n_back / 1e6, bhash, a.steps, a.batch * a.ctx, a.threads), flush=True)
    while step < a.steps:
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        x = next(it).to(dev)
        # --accum N：一个 step 的 batch 切成 N 个 micro-batch，各做一次前向 + 分块回传，梯度累加后再更新。
        # 显存放不下整个 batch 的激活时用（数值上等价于一次算完，区别只在求和的顺序）；默认 1 = 不切。
        for xm in (torch.chunk(x, a.accum) if a.accum > 1 else (x,)):
            with autocast():
                h = model(xm, cos, sin)[:, :-1].reshape(-1, a.d)
            nll = chunked_ce_loss(model.head, h.float(), xm[:, 1:].reshape(-1), loss_chunk, autocast(),
                                  scaler if (a.fp16 and dev.type == 'cuda') else None, ce_fp16=amp)
            run_loss += float(nll)
            run_n += xm.shape[0] * (a.ctx - 1)
        scaler.unscale_(opt)                               # fp32 时 GradScaler 是关闭的，下面三步等价于原来的 clip / step
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        steps_done += 1
        if step in eval_steps or step == a.steps:
            model.eval()
            ev, tot_nll, tot_b, zh_nll, zh_b = {}, 0.0, 0, 0.0, 0
            for g, ids, lens, by in groups:
                n, nt, nb = eval_group(model, ids, lens, by, a.ctx, 64, cos, sin, 64, 49152, loss_chunk, dev, autocast(), cls_t, tacc)
                ev[g] = {'nll': n, 'tokens': nt, 'bytes': nb, 'bpb': n / (nb * LN2)}
                tot_nll += n
                tot_b += nb
                if g.startswith('zh') or g == 'mm_tail':
                    zh_nll += n
                    zh_b += nb
            now = time.time()
            rec = {'step': step, 'tokens_seen': step * a.batch * a.ctx, 'MB_seen': step * a.batch * a.ctx * bytes_per_token / 2**20,
                   'train_nats_per_token': run_loss / max(1, run_n), 'train_bpb': run_loss / max(1e-9, run_n * bytes_per_token * LN2),
                   'lr': lr_at(step), 'bpbset': ev['bpbset']['bpb'] if 'bpbset' in ev else None,
                   'bpb_all': tot_nll / (tot_b * LN2), 'bpb_zh': zh_nll / max(1e-9, zh_b * LN2),
                   'eval': {g: round(v['bpb'], 5) for g, v in ev.items()},
                   'tok_per_s': steps_done * a.batch * a.ctx / max(1e-9, now - t_last), 'wall_s': round(now - t_start, 1)}
            if tacc is not None:
                # 各类型的 ΣNLL / 个数（nats）；类型顺序：头部 / ts / te / rs / rc / re
                rec['type_nll'] = {'names': ['head', 'ts', 'te', 'rs', 'rc', 're'], 'nll': tacc[0].tolist(), 'count': tacc[1].tolist()}
                tacc[0].zero_()
                tacc[1].zero_()
            run_loss, run_n, steps_done = 0.0, 0, 0
            t_last = now
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            print('step %5d | %.0f MB seen | train %.4f | bpbset %.4f | all %.4f | zh %.4f | %.0f tok/s | %.0fs' % (
                step, rec['MB_seen'], rec['train_nats_per_token'], rec['bpbset'] or 0, rec['bpb_all'], rec['bpb_zh'], rec['tok_per_s'], rec['wall_s']), flush=True)
            model.train()
            if ref_pts and step >= a.stop_after and rec['bpbset']:
                rv = ref_at(step)
                behind = behind + 1 if rec['bpbset'] > rv * (1 + a.stop_margin) else 0
                if behind >= a.stop_hits:
                    stopped = {'reason': 'overtaken', 'step': step, 'bpbset': rec['bpbset'], 'ref': a.stop_ref, 'ref_bpbset': rv,
                               'behind': rec['bpbset'] / rv - 1, 'consecutive_evals': behind, 'margin': a.stop_margin}
                    print('STOP early: behind %s by %+.1f%% at step %d (%.4f vs %.4f) for %d consecutive evals -> not training further'
                          % (os.path.basename(a.stop_ref.rstrip('\\/')), 100 * stopped['behind'], step, rec['bpbset'], rv, behind), flush=True)
                    break
        if step % a.save_every == 0 or step == a.steps:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step, 'epoch': state['epoch'], 'pos': state['pos'],
                        'perm': state['perm'], 'rng': rng.bit_generator.state}, os.path.join(run_dir, 'ckpt.pt.tmp'))
            os.replace(os.path.join(run_dir, 'ckpt.pt.tmp'), os.path.join(run_dir, 'ckpt.pt'))
    cfg['final'] = json.loads(open(log_path, encoding='utf-8').read().strip().split('\n')[-1])
    cfg['wall_s'] = round(time.time() - t_start, 1)
    if stopped:
        cfg['stopped'] = stopped
    json.dump(cfg, open(os.path.join(run_dir, 'final.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if a.keep_final:
        torch.save({'model': {k: v.cpu() for k, v in model.state_dict().items()}, 'cfg': cfg}, os.path.join(run_dir, 'final.pt.tmp'))
        os.replace(os.path.join(run_dir, 'final.pt.tmp'), os.path.join(run_dir, 'final.pt'))
    if os.path.exists(os.path.join(run_dir, 'ckpt.pt')):
        os.remove(os.path.join(run_dir, 'ckpt.pt'))
    print('DONE %s seed %d | bpbset %.4f | all %.4f | zh %.4f | %.0fs%s' % (
        a.tok, a.seed, cfg['final']['bpbset'], cfg['final']['bpb_all'], cfg['final']['bpb_zh'], cfg['wall_s'],
        ' | STOPPED EARLY at step %d (behind %s by %+.1f%%)' % (stopped['step'], os.path.basename(stopped['ref'].rstrip('\\/')), 100 * stopped['behind']) if stopped else ''),
        flush=True)


if __name__ == '__main__':
    main()
