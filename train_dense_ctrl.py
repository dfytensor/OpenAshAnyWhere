# -*- coding: utf-8 -*-
"""train_dense_ctrl.py — 「赢稠密 FFN」战役的正对照（positive control）：把稠密 GM-6 的 FFN 直接加宽。

其余与 train_cm_moe_v3.py 的 28,000 步 = 344M 严格单 epoch 协议逐项相同（同数据、同窗口顺序种子 23、同学习率计划、同评测）。
为什么要做：三代 CM-MoE 都没赢过稠密 FFN，原因可能是路由机制，也可能是这个数据量下稠密模型本来就不缺容量。
  如果连「直接加宽 FFN」（既多给参数也多给算力）都赢不了基线，那么任何「等算力换容量」的设计在这个测试床上都不可能
  显出增益，三代的「没赢」就既不支持也不反对任何结论。预注册见 REPORT_v35.md「CTRL-1」。

用法：
  train_dense_ctrl.py --tag ctrl_2016 --inter 2016 --stop_after 200 --out <dir>   # 复现门：须与 cm_0 前 200 步逐步一致
  train_dense_ctrl.py --tag ctrl_3072 --inter 3072 --out <dir>
初始化：inter=2016 走 build_gdn_ptr()（与基线逐位相同）；其他宽度在 torch.manual_seed(init_seed) 之后直接构造一次。
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from diag_dy_recall import KS, build_batches                       # noqa: E402
from baseline_gdn_mem import GatedDeltaNetPtrForCausalLM, GatedDeltaNetConfig, VOC, build_gdn_ptr   # noqa: E402

BASE_PARAMS = 105_949_310          # cm_0 / GM-6（inter = 2016）
BASE_INTER = 2016


class DenseCtrl(nn.Module):
    """纯 GM-6（GDN 主干 + 输出端 EST-PTR），仅 FFN 宽度可调。接口与 GDNCMMoEV3Wrapper(num_experts=0) 相同。"""

    def __init__(self, inter, layers=5, est_slots=16384, gate_hidden=32, init_seed=2024, vocab_size=None):
        super().__init__()
        torch.manual_seed(init_seed)
        self.inter = int(inter)
        self.vocab_size = int(vocab_size) if vocab_size else int(VOC)
        if self.inter == BASE_INTER and int(layers) == 5 and self.vocab_size == int(VOC):
            self.model = build_gdn_ptr()
        else:
            # 非 5 层 / 非 2016 / 非默认词表：直接构造（build_gdn_ptr 的等规模搜索会为了压到 GDN 参数量而把 FFN 缩得很窄，不适用于这里）
            cfg = GatedDeltaNetConfig(vocab_size=self.vocab_size, hidden_size=768, num_hidden_layers=int(layers),
                                      intermediate_size=self.inter)
            self.model = GatedDeltaNetPtrForCausalLM(cfg, est_slots=est_slots, gate_hidden=gate_hidden)

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def active_params(self):
        return self.total_params

    @property
    def ffn_macs_per_token(self):
        return 5 * 3 * 768 * self.inter

    def forward_loss(self, ids, targets, **_):
        labels = torch.cat([targets[:, -1:], targets[:, :-1]], dim=1)
        out = self.model(input_ids=ids, labels=labels, mem_ids=ids)
        return out.loss, None

    @torch.no_grad()
    def forward(self, x, **_):
        return self.model(input_ids=x, mem_ids=x).logits, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', type=str, required=True)
    ap.add_argument('--inter', type=int, required=True)
    ap.add_argument('--steps', type=int, default=28000)
    ap.add_argument('--warmup', type=int, default=800)
    ap.add_argument('--eval_every', type=int, default=4000)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--seq_len', type=int, default=384)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--init_seed', type=int, default=2024)
    ap.add_argument('--span_seed', type=int, default=23)
    ap.add_argument('--data', type=str, default='minimind_data/pretrain_cached_1270238_384.pt')
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--stop_after', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    DEV = 'cuda'
    AC = torch.autocast('cuda', dtype=torch.bfloat16)

    stream = load_stream(args.data)
    if stream.device.type != 'cpu':
        stream = stream.cpu()
    n_val = 200_000
    val_stream = stream[-n_val:].to(DEV)
    train_stream = stream[:-n_val]
    L, BS = args.seq_len, args.batch_size
    n_disjoint = train_stream.numel() // (L + 1)
    assert n_disjoint >= args.steps * BS
    train_blocks = train_stream[:n_disjoint * (L + 1)].view(n_disjoint, L + 1)
    gen = torch.Generator(device='cpu').manual_seed(args.span_seed)
    perm = torch.randperm(n_disjoint, generator=gen)

    model = DenseCtrl(args.inter, init_seed=args.init_seed).to(DEV)
    print('[%s] FFN inter=%d | params: %s (%.2f%% of GM-6) | FFN MACs/token %.2fM (%.2f%% of GM-6) | disjoint 1-ep windows: %d' % (
        args.tag, args.inter, f'{model.total_params:,}', 100.0 * model.total_params / BASE_PARAMS,
        model.ffn_macs_per_token / 1e6, 100.0 * model.ffn_macs_per_token / (5 * 3 * 768 * BASE_INTER), args.steps * BS), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    def lr_scale(step):
        if step <= args.warmup:
            return step / max(1, args.warmup)
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    @torch.no_grad()
    def eval_len(l_):
        vw = val_stream.unfold(0, l_ + 1, 1)
        bs_e = max(2, (32 * 384) // l_)
        n_win = min(256, vw.shape[0])
        stride = max(1, vw.shape[0] // n_win)
        starts = torch.arange(0, n_win, device=DEV) * stride
        model.eval()
        tot, cnt = 0.0, 0
        for s_ in range(0, n_win, bs_e):
            win = vw[starts[s_:s_ + bs_e]]
            with AC:
                loss_, _ = model.forward_loss(win[:, :-1], win[:, 1:])
            tot += loss_.item() * win[:, :-1].numel()
            cnt += win[:, :-1].numel()
        model.train()
        torch.cuda.empty_cache()
        return tot / cnt

    @torch.no_grad()
    def eval_recall():
        model.eval()
        PREFIX, A_SPAN = 64, 24
        out_r = {}
        for gap in (32, 64, 128, 256, 384):
            p0 = PREFIX + A_SPAN + gap
            t_idx = [p0 + k - 1 for k in KS]
            y_idx = [p0 + k for k in KS]
            batches = build_batches(stream, gap, A_SPAN=A_SPAN, PREFIX=PREFIX, BS=16, NBATCH=6)
            n_ = len(batches) * 16 * len(KS)
            ce_r = ce_f = 0.0
            for rep, fre in batches:
                rep, fre = rep.to(DEV), fre.to(DEV)
                with AC:
                    lg_r, _ = model(rep)
                    lg_f, _ = model(fre)
                ce_r += (-torch.log_softmax(lg_r[:, t_idx].float(), -1).gather(-1, rep[:, y_idx][..., None]).squeeze(-1)).sum().item()
                ce_f += (-torch.log_softmax(lg_f[:, t_idx].float(), -1).gather(-1, fre[:, y_idx][..., None]).squeeze(-1)).sum().item()
            ce_r /= n_
            ce_f /= n_
            out_r[str(gap)] = [round(ce_r, 5), round(ce_f, 5), round(ce_f - ce_r, 5)]
            print('[%s]   >> recall gap=%3d | rep %.3f / fresh %.3f -> gain %+.3f' % (
                args.tag, gap, ce_r, ce_f, ce_f - ce_r), flush=True)
        model.train()
        torch.cuda.empty_cache()
        return out_r

    torch.cuda.reset_peak_memory_stats()
    log = []
    t0 = time.time()
    max_step = args.stop_after if args.stop_after > 0 else args.steps
    model.train()
    for step in range(1, max_step + 1):
        sc = lr_scale(step)
        cur_lr = args.lr * sc
        for g in opt.param_groups:
            g['lr'] = cur_lr
        idx = perm[(step - 1) * BS: step * BS]
        win = train_blocks[idx].to(DEV, non_blocking=True)
        x, y = win[:, :-1], win[:, 1:]

        opt.zero_grad(set_to_none=True)
        with AC:
            loss, _ = model.forward_loss(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 200 == 0 or step == max_step:
            ms = (time.time() - t0) / step * 1e3
            print('[%s] step %5d | loss %.5f | lr %.2e | %.0f ms/step' % (args.tag, step, loss.item(), cur_lr, ms), flush=True)
            rec = {'step': step, 'train_loss': round(loss.item(), 5), 'lr': cur_lr, 'ms_per_step': round(ms, 2)}
            if step % args.eval_every == 0 or step == max_step:
                v384, v1024, v2048 = eval_len(384), eval_len(1024), eval_len(2048)
                rec.update({
                    'val_384': round(v384, 5), 'ppl_384': round(math.exp(v384), 4),
                    'val_1024': round(v1024, 5), 'ppl_1024': round(math.exp(v1024), 4),
                    'val_2048': round(v2048, 5), 'ppl_2048': round(math.exp(v2048), 4),
                })
                print('[%s]   >> val @384 %.4f (ppl %.2f) | @1024 %.4f (ppl %.2f) | @2048 %.4f (ppl %.2f)' % (
                    args.tag, v384, math.exp(v384), v1024, math.exp(v1024), v2048, math.exp(v2048)), flush=True)
            log.append(rec)

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    total_ms = (time.time() - t0) / max_step * 1e3
    recall = eval_recall() if args.stop_after == 0 else {}
    if args.stop_after == 0:
        torch.save(model.state_dict(), os.path.join(args.out, 'model.pt'))

    final_eval = [r for r in log if 'ppl_384' in r][-1]
    summary = {
        'tag': args.tag, 'inter': args.inter,
        'total_params': model.total_params, 'active_params': model.active_params,
        'param_ratio_vs_gm6': round(model.total_params / BASE_PARAMS, 5),
        'ffn_macs_per_token': model.ffn_macs_per_token,
        'peak_vram_gb': round(peak_vram_gb, 3), 'ms_per_step': round(total_ms, 2),
        'steps': max_step, 'tokens': max_step * BS * L,
        'final_ppl_384': final_eval['ppl_384'], 'final_ppl_1024': final_eval['ppl_1024'], 'final_ppl_2048': final_eval['ppl_2048'],
        'recall': recall, 'recall_mean': round(sum(v[2] for v in recall.values()) / len(recall), 5) if recall else None,
        'log': log,
    }
    open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf-8').write(json.dumps(summary, ensure_ascii=False, indent=2))
    print('[%s] DONE | peak VRAM %.2f GB | %.1f ms/step | final ppl %.2f / %.2f / %.2f | recall %s' % (
        args.tag, peak_vram_gb, total_ms,
        summary['final_ppl_384'], summary['final_ppl_1024'], summary['final_ppl_2048'],
        ('%+.3f' % summary['recall_mean']) if summary['recall_mean'] is not None else '-'), flush=True)


if __name__ == '__main__':
    main()
