# -*- coding: utf-8 -*-
"""train_cm_moe_v3.py — OpenASH-SSD 阶段二 v3（等 FLOPs 拆分 + 归一化 Top-1 路由 w≡1 + Aux-Loss-Free 偏置均衡）严格 1-epoch 缩放训练。"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from fastdata import load_stream                                   # noqa: E402
from cm_moe_v3 import GDNCMMoEV3Wrapper                             # noqa: E402
from diag_dy_recall import KS, build_batches                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', type=str, required=True)
    ap.add_argument('--num_experts', type=int, required=True)
    ap.add_argument('--shared_inter', type=int, default=1024)
    ap.add_argument('--expert_inter', type=int, default=1024)
    ap.add_argument('--chunk_size', type=int, default=32)
    ap.add_argument('--lookahead', type=int, default=16)
    ap.add_argument('--bias_lr', type=float, default=0.005)
    ap.add_argument('--z_coef', type=float, default=1e-3)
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
    ap.add_argument('--export_bin', action='store_true')
    ap.add_argument('--stop_after', type=int, default=0)
    # 只杀不捧的守门（v2 链漏设，这里补上）：基线 cm_0 在第 20000 步 @384 的 ppl 是 7.78；前期验证点分辨不出容量差异
    #   （v2 的门控 4k 步时就已塌到 0.023，ppl 却贴着基线到 12k），所以守门放在后半段。线 = 7.78 × 1.05。
    ap.add_argument('--kill_step', type=int, default=20000)
    ap.add_argument('--kill_line', type=float, default=8.169)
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

    model = GDNCMMoEV3Wrapper(
        num_experts=args.num_experts, shared_inter=args.shared_inter, expert_inter=args.expert_inter,
        chunk_size=args.chunk_size, lookahead=args.lookahead, init_seed=args.init_seed, z_coef=args.z_coef).to(DEV)
    print('[%s] E=%d | total: %s | active: %s | 1 expert=%.2f MB bf16 | disjoint 1-ep windows: %d' % (
        args.tag, args.num_experts, f'{model.total_params:,}', f'{model.active_params:,}',
        model.single_expert_bytes_bf16 / 1e6, args.steps * BS), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    def lr_scale(step):
        if step <= args.warmup:
            return step / max(1, args.warmup)
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    @torch.no_grad()
    def eval_len(l_, collect_route=False):
        vw = val_stream.unfold(0, l_ + 1, 1)
        bs_e = max(2, (32 * 384) // l_)
        n_win = min(256, vw.shape[0])
        stride = max(1, vw.shape[0] // n_win)
        starts = torch.arange(0, n_win, device=DEV) * stride
        model.eval()
        tot, cnt = 0.0, 0
        route_sum = torch.zeros(max(1, args.num_experts), device=DEV) if (collect_route and args.num_experts > 0) else None
        n_batches = 0
        gate_sum = 0.0
        for s_ in range(0, n_win, bs_e):
            win = vw[starts[s_:s_ + bs_e]]
            with AC:
                loss_, _ = model.forward_loss(win[:, :-1], win[:, 1:])
            tot += loss_.item() * win[:, :-1].numel()
            cnt += win[:, :-1].numel()
            if route_sum is not None and model._cm_ctx.get('expert_counts') is not None:
                route_sum += model._cm_ctx['expert_counts']
                gate_sum += model._cm_ctx.get('mean_gate', 0.0)
                n_batches += 1
        model.train()
        torch.cuda.empty_cache()
        if route_sum is not None and n_batches > 0:
            return tot / cnt, (route_sum / n_batches).cpu(), gate_sum / n_batches
        return (tot / cnt, None, None) if collect_route else (tot / cnt)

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
        if args.num_experts > 0 and step <= int(args.steps * 0.90):
            model.update_balance_bias(bias_lr=args.bias_lr)

        if step == 1 or step % 200 == 0 or step == max_step:
            ms = (time.time() - t0) / step * 1e3
            mg = model._cm_ctx.get('mean_gate', 0.0) if args.num_experts > 0 else 0.0
            print('[%s] step %5d | loss %.3f | gate %.3f | lr %.2e | %.0f ms/step' % (
                args.tag, step, loss.item(), mg, cur_lr, ms), flush=True)
            rec = {'step': step, 'train_loss': round(loss.item(), 5), 'mean_gate': round(mg, 4),
                   'gate_min': (round(model._cm_ctx.get('gate_min', 0.0), 4) if args.num_experts > 0 else None),
                   'lr': cur_lr, 'ms_per_step': round(ms, 2)}
            if step % args.eval_every == 0 or step == max_step:
                v384, dist, val_gate = eval_len(384, collect_route=True)
                v1024 = eval_len(1024)
                v2048 = eval_len(2048)
                rec.update({
                    'val_384': round(v384, 5), 'ppl_384': round(math.exp(v384), 4),
                    'val_1024': round(v1024, 5), 'ppl_1024': round(math.exp(v1024), 4),
                    'val_2048': round(v2048, 5), 'ppl_2048': round(math.exp(v2048), 4),
                })
                extra_s = ''
                if dist is not None:
                    active = int((dist > 0.001).sum().item())
                    p_nz = dist[dist > 0]
                    ent = float(-(p_nz * p_nz.log()).sum().item() / math.log(args.num_experts)) if args.num_experts > 1 else 1.0
                    rec.update({'active_experts': active, 'route_norm_entropy': round(ent, 4),
                                'route_max_share': round(float(dist.max().item()), 4),
                                'val_mean_gate': round(float(val_gate), 4)})
                    extra_s = ' | active %d/%d ent=%.3f max=%.3f gate=%.3f' % (
                        active, args.num_experts, ent, dist.max().item(), val_gate)
                print('[%s]   >> val @384 %.4f (ppl %.2f) | @1024 %.4f (ppl %.2f) | @2048 %.4f (ppl %.2f)%s' % (
                    args.tag, v384, math.exp(v384), v1024, math.exp(v1024), v2048, math.exp(v2048), extra_s), flush=True)
                if args.stop_after == 0 and step == args.kill_step and math.exp(v384) > args.kill_line:
                    rec['KILLED_BY_GATE'] = True
                    log.append(rec)
                    open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf-8').write(json.dumps(
                        {'tag': args.tag, 'num_experts': args.num_experts, 'KILLED_BY_GATE': True, 'killed_at_step': step,
                         'ppl_384_at_kill': rec['ppl_384'], 'kill_line': args.kill_line, 'log': log},
                        ensure_ascii=False, indent=2))
                    print('[%s] KILLED BY GATE at step %d: ppl@384 %.3f > %.3f' % (
                        args.tag, step, rec['ppl_384'], args.kill_line), flush=True)
                    sys.exit(3)
            log.append(rec)

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    total_ms = (time.time() - t0) / max_step * 1e3
    recall = eval_recall() if args.stop_after == 0 else {}
    if args.stop_after == 0:
        torch.save(model.state_dict(), os.path.join(args.out, 'model.pt'))
        if args.export_bin and args.num_experts > 0:
            model.export_experts_ssd_bin(os.path.join(args.out, 'cm_experts.bin'))

    final_eval = [r for r in log if 'ppl_384' in r][-1]
    summary = {
        'tag': args.tag, 'num_experts': args.num_experts, 'shared_inter': args.shared_inter,
        'expert_inter': args.expert_inter, 'total_params': model.total_params, 'active_params': model.active_params,
        'single_expert_mb': round(model.single_expert_bytes_bf16 / 1e6, 2),
        'peak_vram_gb': round(peak_vram_gb, 3), 'ms_per_step': round(total_ms, 2),
        'steps': max_step, 'tokens': max_step * BS * L,
        'final_ppl_384': final_eval['ppl_384'], 'final_ppl_1024': final_eval['ppl_1024'], 'final_ppl_2048': final_eval['ppl_2048'],
        'active_experts': final_eval.get('active_experts'), 'route_norm_entropy': final_eval.get('route_norm_entropy'),
        'route_max_share': final_eval.get('route_max_share'),
        'val_mean_gate': final_eval.get('val_mean_gate') if args.num_experts > 0 else None,
        'recall': recall, 'recall_mean': round(sum(v[2] for v in recall.values()) / len(recall), 5) if recall else None,
        'log': log,
    }
    open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf-8').write(json.dumps(summary, ensure_ascii=False, indent=2))
    print('[%s] DONE | peak VRAM %.2f GB | %.1f ms/step | final ppl %.2f / %.2f / %.2f | recall %s | active %s/%d gate=%s' % (
        args.tag, peak_vram_gb, total_ms,
        summary['final_ppl_384'], summary['final_ppl_1024'], summary['final_ppl_2048'],
        ('%+.3f' % summary['recall_mean']) if summary['recall_mean'] is not None else '-',
        summary['active_experts'], args.num_experts, summary['val_mean_gate']), flush=True)


if __name__ == '__main__':
    main()
