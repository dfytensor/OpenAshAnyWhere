# -*- coding: utf-8 -*-
"""train_ufw.py — 在 Ultra-FineWeb-zh 的 token 语料上做长跑训练（可确定地断点续训）。

模型（--model）：
  gm6  : GM-6（纯 GDN 主干 + 输出端 EST-PTR，105.95M）                    baseline_gdn_mem.FlaMemWrapper(build_gdn_ptr())
  sest : GM-6 + 主机 RAM 常驻的多尺度稀疏记忆表 S-EST（--sest_rows 行）     gdn_sest.GDNSESTWrapper
  cm3  : GM-6 + 等长 FLOPs 的块粘性 Macro-MoE（--num_experts E）            cm_moe_v3.GDNCMMoEV3Wrapper
  pkm  : GM-6 + 等活跃参数门控乘积键记忆层 PKM（spm.GDNPKMWrapper）         默认活跃 105.99M / 总 642.86M
数据：tokenize_corpus.py 的输出（每分片一个 uint16 数组，ufw_data.py 读取）。训练分片内按 (L+1) 不重叠切窗；
      第 ep 个 epoch 的窗口顺序 = default_rng(span_seed + ep) 的排列，第 step 步取其中第 (step−1) % steps_per_epoch 批——
      只由步数决定，不依赖内存状态，所以续训后数据顺序与不中断时完全相同。
协议：bs32 × L=384、lr 3e-4 余弦（warmup 后从峰值降到峰值的 --min_frac）、AdamW(0.9, 0.95, wd 0.01)、bf16、梯度裁剪 1.0。
评测：留出分片（--val_part）上等间隔取 --val_windows 个窗——@384 每 --eval_every 步一次；三个长度 + 召回 + 存检查点每 --full_every 步一次。
续训：每 --save_every 步存 resume.pt（含主模型 + 优化器 + 步数 + 稀疏表状态）并轮转保留 resume_prev.pt，各自带 SHA-256；重启时自动从最近校验通过的一份续（--fresh 则从头）。
"""
import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from ufw_data import UFWCorpus                                    # noqa: E402
from diag_dy_recall import KS, build_batches                      # noqa: E402


def build_model(a, dev='cuda'):
    if a.model == 'gm6':
        if getattr(a, 'ffn_inter', 0) or getattr(a, 'num_layers', 5) != 5 or getattr(a, 'vocab_size', 0):
            # 正对照 / 骨干缩放 / 换分词器（不是候选臂）：加宽 FFN、改变层数或词表大小。只用来当标尺。
            from train_dense_ctrl import DenseCtrl
            return DenseCtrl(a.ffn_inter or 2016, layers=getattr(a, 'num_layers', 5), init_seed=a.init_seed,
                             vocab_size=(getattr(a, 'vocab_size', 0) or None))
        from baseline_gdn_mem import FlaMemWrapper, build_gdn_ptr
        torch.manual_seed(a.init_seed)
        return FlaMemWrapper(build_gdn_ptr())
    if a.model == 'sest':
        from gdn_sest import GDNSESTWrapper
        return GDNSESTWrapper(sest_rows=a.sest_rows, row_dim=128, inject_layer=1, init_seed=a.init_seed,
                              shrink_ffn=getattr(a, 'sest_shrink', 0))
    if a.model == 'cm3':
        from cm_moe_v3 import GDNCMMoEV3Wrapper
        return GDNCMMoEV3Wrapper(num_experts=a.num_experts, shared_inter=1024, expert_inter=1024, init_seed=a.init_seed)
    if a.model == 'pkm':
        from spm import GDNPKMWrapper
        layers = tuple(int(x) for x in a.pkm_layers.split(',') if x.strip())
        tk, tdir = getattr(a, 'pkm_table', 'gpu'), (getattr(a, 'pkm_table_dir', '') or None)
        assert tk not in ('host', 'file') or bool(tdir), "--pkm_table host|file needs --pkm_table_dir (on the WSL ext4 disk, e.g. /var/tmp/openash_tables/<run>)"
        fresh = bool(getattr(a, 'fresh', False)) or not (os.path.exists(os.path.join(a.out, 'resume.pt'))
                                                         or os.path.exists(os.path.join(a.out, 'resume_prev.pt')))
        return GDNPKMWrapper(layers=layers, n_side=a.pkm_side, d_half=128, d_v=a.pkm_dv, k=a.pkm_k,
                             shrink_ffn=a.pkm_shrink, init_seed=a.init_seed, device=dev,
                             opt_dtype=getattr(a, 'pkm_opt_dtype', 'fp32'), num_layers=getattr(a, 'num_layers', 5),
                             table_kind=tk, table_dir=tdir, table_fresh=fresh)
    raise ValueError(a.model)


def sha256_file(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class _HashingWriter:
    """torch.save 的目标文件包装：在写入的同时计算 SHA-256，关闭前 fsync。
    2026-12-20 改。此前是写完后从盘上读回来算哈希。在 WSL 挂载的 Windows 盘上出现过一次「写后读不一致」：
    读回算出的哈希与最终落盘的内容不符（UFW-S10 第 190,000 步的续训档因此被校验门误拒；事后核对，文件本身完好，
    914 个数据块的 CRC 全部通过）。现在哈希针对的是交给文件系统的那些字节，不再依赖读回。"""

    def __init__(self, path):
        self._f = open(path, 'wb')
        self._h = hashlib.sha256()
        self.nbytes = 0

    def write(self, b):
        self._h.update(b)
        self.nbytes += len(b)
        return self._f.write(b)

    def flush(self):
        self._f.flush()

    def fileno(self):
        return self._f.fileno()

    def close(self):
        if not self._f.closed:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()

    @property
    def closed(self):
        return self._f.closed

    @property
    def hexdigest(self):
        return self._h.hexdigest()


def zip_member_crc_report(path):
    """诊断用：按 zip 中央目录逐个成员核对 CRC32（torch 检查点里每个张量一个成员，CRC 由写入方按内存里的数据算出）。
    返回 (通过数, 总数, 失败成员名前几个)。只读文件一遍。"""
    import struct
    import zipfile
    import zlib
    try:
        infos = zipfile.ZipFile(path).infolist()
    except Exception as e:                               # 连中央目录都读不出来：整个文件不可用
        return 0, 0, ['<unreadable zip: %s>' % type(e).__name__]
    bad = []
    with open(path, 'rb') as f:
        for info in infos:
            f.seek(info.header_offset)
            hdr = f.read(30)
            nlen, elen = struct.unpack('<HH', hdr[26:30])
            f.seek(info.header_offset + 30 + nlen + elen)
            crc, remaining = 0, info.compress_size
            while remaining > 0:
                chunk = f.read(min(1 << 24, remaining))
                if not chunk:
                    bad.append(info.filename + ' (short)')
                    break
                crc = zlib.crc32(chunk, crc) & 0xffffffff
                remaining -= len(chunk)
            if remaining == 0 and crc != info.CRC:
                bad.append(info.filename)
    return len(infos) - len(bad), len(infos), bad[:8]


def parse_parts(s):
    out = []
    for piece in s.split(','):
        if '-' in piece:
            lo, hi = piece.split('-')
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(piece))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['gm6', 'sest', 'cm3', 'pkm'], required=True)
    ap.add_argument('--sest_rows', type=int, default=0)
    ap.add_argument('--sest_shrink', type=int, default=0,
                    help='model sest: shrink the layer-1 FFN from 2016 to this width so that active params stay <= GM-6 (0 = no shrink)')
    ap.add_argument('--lr_sest', type=float, default=3e-3)
    ap.add_argument('--num_experts', type=int, default=0)
    ap.add_argument('--ffn_inter', type=int, default=0,
                    help='model gm6 only: FFN intermediate width (0 = 2016, bit-identical to the default). > 2016 is a positive control '
                         'that exceeds GM-6 in active params and FLOPs - never a candidate arm.')
    ap.add_argument('--pkm_layers', default='1,2,3,4')
    ap.add_argument('--num_layers', type=int, default=5,
                    help='backbone depth for model gm6 (default 5 = GM-6). A different depth is a backbone-scaling reference, not a candidate arm.')
    ap.add_argument('--vocab_size', type=int, default=0,
                    help='model gm6 with a non-legacy tokenizer: vocabulary size of the tokens in --token_dir (0 = the legacy 23,004).')
    ap.add_argument('--pkm_side', type=int, default=512)
    ap.add_argument('--pkm_dv', type=int, default=512)
    ap.add_argument('--pkm_k', type=int, default=8)
    ap.add_argument('--pkm_shrink', type=int, default=1536)
    ap.add_argument('--pkm_opt_dtype', choices=['fp32', 'bf16'], default='fp32',
                    help='storage precision of the table Adam moments (V stays fp32); bf16 = 8 GB per 1e9 values instead of 12')
    ap.add_argument('--lr_pkm', type=float, default=1e-3)
    ap.add_argument('--pkm_table', choices=['gpu', 'host_moments', 'host', 'file'], default='gpu',
                    help='model pkm: where the value table and its Adam moments live. gpu = the original (all in GPU memory); '
                         'host_moments = values in GPU memory, moments in pinned host memory; host = values and moments in anonymous '
                         'host memory, snapshots on disk; file = values and moments in a memory-mapped file, snapshots on disk. '
                         'host and file need --pkm_table_dir (on the WSL ext4 disk)')
    ap.add_argument('--pkm_table_dir', default='', help='directory for the table snapshots (and live files for --pkm_table file)')
    ap.add_argument('--token_dir', default='/mnt/f/OpenASH_data/ufw_zh_tokens')
    ap.add_argument('--train_parts', default='1-9')
    ap.add_argument('--val_part', type=int, default=10)
    ap.add_argument('--steps', type=int, default=0, help='total optimizer steps (0 = derive from --epochs)')
    ap.add_argument('--epochs', type=float, default=0.0, help='with --steps 0: steps = steps_per_epoch x epochs (one pass over the data = 1)')
    ap.add_argument('--ref_log', default='', help='kill-only gate: log.jsonl of the reference run')
    ap.add_argument('--ref_kill_step', type=int, default=0)
    ap.add_argument('--ref_kill_frac', type=float, default=1.10, help='kill if ppl384 at --ref_kill_step > reference ppl384 there x this')
    ap.add_argument('--warmup', type=int, default=2000)
    ap.add_argument('--min_frac', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--accum', type=int, default=1,
                    help='gradient accumulation micro-steps: the batch of --batch_size windows is split along the batch dimension '
                         'and forwarded in accum equal slices (each loss divided by accum). The optimizer step is the same as for '
                         'the full batch up to floating-point summation order; use it when the full batch does not fit in GPU memory.')
    ap.add_argument('--seq_len', type=int, default=384)
    ap.add_argument('--eval_every', type=int, default=5000)
    ap.add_argument('--full_every', type=int, default=50000)
    ap.add_argument('--save_every', type=int, default=10000)
    ap.add_argument('--snapshot_every', type=int, default=0,
                    help='save a model_step*.pt weight snapshot only every N steps at full evaluations (0 = every full evaluation, the original '
                         'behaviour). Resume files are not affected.')
    ap.add_argument('--val_windows', type=int, default=256)
    ap.add_argument('--init_seed', type=int, default=2024)
    ap.add_argument('--span_seed', type=int, default=23)
    ap.add_argument('--stop_after', type=int, default=0)
    ap.add_argument('--no_resume_recheck', dest='resume_recheck', action='store_false',
                    help='skip the diagnostic read-back hash after each resume save (default: do it and log whether it matches)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--fresh', action='store_true', help='ignore any existing resume.pt')
    ap.add_argument('--init_resume_from', default='',
                    help='continue from a finished run: path to its resume.pt (with the .sha sidecar). Used only while this run has no '
                         'resume file of its own. Step numbers continue from the loaded step (token accounting of the whole lineage); the '
                         'learning-rate schedule (warmup + cosine over --steps NEW steps), the data order and the PKM aux-bias window '
                         'restart from it.')
    ap.add_argument('--in_ram', action='store_true', help='load token arrays into anonymous RAM instead of mmap (uses ~11 GB RAM)')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    DRY = os.environ.get('UFW_DRY_RUN') == '1'             # 空跑：参数、数据加载与哈希校验、模型构建都在 CPU 上走一遍
    DEV = 'cpu' if DRY else 'cuda'
    AC = torch.autocast('cuda', dtype=torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    L, BS = a.seq_len, a.batch_size
    log_path = os.path.join(a.out, 'log.jsonl')

    def log(rec):
        rec['t'] = round(time.time(), 1)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    t0 = time.time()
    train_parts = parse_parts(a.train_parts)
    corpus = UFWCorpus(a.token_dir, train_parts, L, in_ram=a.in_ram)
    val = UFWCorpus(a.token_dir, [a.val_part], L, in_ram=a.in_ram)
    steps_per_epoch = corpus.total_windows // BS
    if a.steps <= 0:
        assert a.epochs > 0, 'give --steps or --epochs'
        a.steps = int(steps_per_epoch * a.epochs)
    ref_ppl = None
    if a.ref_log and a.ref_kill_step > 0:
        for l_ in open(a.ref_log, encoding='utf-8'):
            r_ = json.loads(l_)
            if r_.get('step') == a.ref_kill_step and 'ppl384' in r_:
                ref_ppl = float(r_['ppl384'])
        assert ref_ppl is not None, 'reference log has no ppl384 at step %d' % a.ref_kill_step
    has_resume = (not a.fresh) and (os.path.exists(os.path.join(a.out, 'resume.pt')) or os.path.exists(os.path.join(a.out, 'resume_prev.pt')))
    log({'msg': 'data', 'train_parts': train_parts, 'train_tokens': corpus.total_tokens, 'train_windows': corpus.total_windows,
         'steps_per_epoch': steps_per_epoch, 'steps': a.steps, 'val_part': a.val_part, 'val_tokens': val.total_tokens,
         'load_s': round(time.time() - t0, 1), 'resumed': has_resume,
         'kill_gate': (None if ref_ppl is None else {'step': a.ref_kill_step, 'line': round(ref_ppl * a.ref_kill_frac, 4)})})

    model = build_model(a, dev=DEV).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    n_tot = getattr(model, 'total_params', n_par)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(not DRY))
    log({'msg': 'model', 'model': a.model, 'gpu_params': n_par, 'total_params': n_tot,
         'sest_rows': a.sest_rows, 'sest_shrink': a.sest_shrink, 'num_experts': a.num_experts, 'ffn_inter': a.ffn_inter,
         'num_layers': a.num_layers,
         'vocab_size': int(getattr(getattr(getattr(model, 'model', None), 'config', None), 'vocab_size', 0) or 0),
         'pkm_cfg': (model.cfg if a.model == 'pkm' else None)})

    rpath = os.path.join(a.out, 'resume.pt')
    ppath = os.path.join(a.out, 'resume_prev.pt')
    start_step, sched_origin = 0, 0
    if a.fresh:
        pass
    else:
        # 续训档与它的 SHA-256 是两个文件，进程若恰好在两次替换之间被杀，新档配的是旧哈希。
        # 所以保留上一份（resume_prev.pt），按「新的优先」逐个校验哈希，用第一份校验通过的。
        cands = [rpath, ppath]
        if a.init_resume_from and not any(os.path.exists(c) for c in cands):
            cands.append(a.init_resume_from)                 # 接着训：本目录还没有自己的续训档时，以指定运行结束时的续训档为起点
        for cand in cands:
            if not (os.path.exists(cand) and os.path.exists(cand + '.sha')):
                continue
            want = open(cand + '.sha').read().strip()
            got = sha256_file(cand)
            if want != got:
                # 哈希不符：仍然拒绝（fail-closed 语义不变），但顺手做一次成员级 CRC 诊断并写进日志，
                # 以区分「内容真的坏了」和「写入时记下的哈希不准」（见 _HashingWriter 的说明）。
                ok_n, tot_n, bad_names = zip_member_crc_report(cand)
                log({'msg': 'resume_candidate_rejected', 'file': os.path.basename(cand), 'expected': want[:16], 'got': got[:16],
                     'member_crc_ok': '%d/%d' % (ok_n, tot_n), 'member_crc_bad': bad_names})
                continue
            st = torch.load(cand, map_location='cpu', weights_only=True)
            if a.model == 'sest':
                if st.get('sest_table') is None:
                    raise RuntimeError('resume has no S-EST table state')
                tb = model.sest_table
                tb.weight.copy_(st['sest_table'][0])
                tb.exp_avg.copy_(st['sest_table'][1])
                tb.exp_avg_sq.copy_(st['sest_table'][2])
                tb.row_step.copy_(st['sest_table'][3])
            if a.model == 'pkm':
                if st.get('pkm_tables') is None:
                    raise RuntimeError('resume has no PKM table state')
                model.load_extra_state(st['pkm_tables'])
            model.load_state_dict(st['model'], strict=True)
            opt.load_state_dict(st['opt'])
            start_step = int(st['step'])
            log({'msg': 'resumed', 'from_step': start_step, 'file': os.path.basename(cand)})
            if cand == a.init_resume_from:
                sched_origin = start_step                     # 接着训：学习率计划与数据顺序从这里重新开始，步号连续
                log({'msg': 'continued', 'from_file': a.init_resume_from, 'origin_step': start_step, 'new_steps': a.steps,
                     'new_train_parts': train_parts})
            elif 'sched_origin' in st:
                sched_origin = int(st['sched_origin'])        # 续训自己：沿用接着训的起点（步号 / 学习率计划 / 数据顺序连续）
            else:
                # 旧版续训档没有 sched_origin（2027-01-01 修复前存的）：从本目录日志的 continued 记录恢复起点
                lp = os.path.join(a.out, 'log.jsonl')
                if os.path.exists(lp):
                    for l_ in open(lp, encoding='utf-8'):
                        try:
                            r_ = json.loads(l_)
                        except ValueError:
                            continue
                        if r_.get('msg') == 'continued' and 'origin_step' in r_:
                            sched_origin = int(r_['origin_step'])
                log({'msg': 'sched_origin_recovered', 'sched_origin': sched_origin})
            del st
            break
    if os.environ.get('UFW_DRY_RUN') == '1':          # 空跑：只验证参数、数据加载与哈希校验、模型构建（不碰 GPU）
        log({'msg': 'dry_run', 'gpu_params': n_par, 'total_params': n_tot, 'steps_per_epoch': steps_per_epoch,
             'start_step': start_step, 'peak_ram_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)})
        return

    # PKM 首次启动：用训练集前 4 批真实查询样本做数据相关子键初始化（Lample et al.）
    if a.model == 'pkm' and start_step == 0:
        model.eval()
        model.collect_queries(True)
        g_init = np.random.default_rng(a.init_seed + 997)
        init_idx = g_init.choice(corpus.total_windows, size=min(4 * BS, corpus.total_windows), replace=False)
        with torch.no_grad():
            for s_ in range(0, len(init_idx), BS):
                w_ = corpus.gather(init_idx[s_:s_ + BS]).to(DEV)
                with AC:
                    model(w_[:, :-1])
        model.init_keys_from_collected(seed=a.init_seed)
        model.train()
        log({'msg': 'pkm_keys_inited', 'samples': int(len(init_idx) * L)})

    def lr_scale(step):
        s_ = step - sched_origin                               # 接着训：warmup + 余弦按「新的 --steps 步」从头排
        if s_ <= a.warmup:
            return s_ / max(1, a.warmup)
        p = (s_ - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_frac + (1.0 - a.min_frac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    VW = {l_: val.val_windows(0, a.val_windows, l_) for l_ in (384, 1024, 2048)}
    VS = torch.from_numpy(np.asarray(val.arrays[0][:40_000_000], dtype=np.int64))    # 召回探针用的留出流

    @torch.no_grad()
    def eval_len(l_, collect_stats=False):
        model.eval()
        if collect_stats and a.model == 'pkm':
            model.start_stats()
        vw = VW[l_]
        bs_e = max(2, (32 * 384) // l_)
        tot = 0.0
        for s_ in range(0, vw.shape[0], bs_e):
            win = vw[s_:s_ + bs_e].to(DEV)
            with AC:
                loss_, _ = model.forward_loss(win[:, :-1], win[:, 1:])
            tot += loss_.item() * win.shape[0]
        pkm_st = model.finish_stats() if (collect_stats and a.model == 'pkm') else None
        model.train()
        return tot / vw.shape[0], pkm_st

    @torch.no_grad()
    def eval_recall():
        model.eval()
        out_r = {}
        NB, BSZ = 6, 16
        n_ = NB * BSZ * len(KS)
        for gap in (32, 64, 128, 256, 384):
            p0 = 64 + 24 + gap
            t_idx, y_idx = [p0 + k - 1 for k in KS], [p0 + k for k in KS]
            batches = build_batches(VS, gap, A_SPAN=24, PREFIX=64, BS=BSZ, NBATCH=NB)
            ce_r = ce_f = 0.0
            for rep, fre in batches:
                rep, fre = rep.to(DEV), fre.to(DEV)
                with AC:
                    lg_r, _ = model(rep)
                    lg_f, _ = model(fre)
                ce_r += (-torch.log_softmax(lg_r[:, t_idx].float(), -1).gather(-1, rep[:, y_idx][..., None]).squeeze(-1)).sum().item()
                ce_f += (-torch.log_softmax(lg_f[:, t_idx].float(), -1).gather(-1, fre[:, y_idx][..., None]).squeeze(-1)).sum().item()
            out_r[str(gap)] = round(ce_f / n_ - ce_r / n_, 4)
        model.train()
        torch.cuda.empty_cache()
        return out_r

    def save_resume(step):
        # 先把当前的一份轮转为 prev（连同它的哈希），再写新的一份；两份各自带哈希，启动时按「新的优先」校验。
        if os.path.exists(ppath):
            os.remove(ppath)
        if os.path.exists(ppath + '.sha'):
            os.remove(ppath + '.sha')
        if os.path.exists(rpath):
            os.replace(rpath, ppath)
        if os.path.exists(rpath + '.sha'):
            os.replace(rpath + '.sha', ppath + '.sha')
        tmp = rpath + '.tmp'
        st = {'model': {k: v.detach().to('cpu') for k, v in model.state_dict().items()}, 'opt': opt.state_dict(),
              'step': step, 'sched_origin': sched_origin, 'args': vars(a)}
        if a.model == 'sest':
            tb = model.sest_table
            st['sest_table'] = (tb.weight.clone(), tb.exp_avg.clone(), tb.exp_avg_sq.clone(), tb.row_step.clone())
        if a.model == 'pkm':
            st['pkm_tables'] = model.extra_state()
        hw = _HashingWriter(tmp)
        torch.save(st, hw)
        hw.close()
        h = hw.hexdigest                                  # 写入字节的哈希（不从盘上读回）
        open(rpath + '.sha.tmp', 'w').write(h)
        os.replace(rpath + '.sha.tmp', rpath + '.sha')
        os.replace(tmp, rpath)
        if a.resume_recheck:
            # 只做诊断、不改变判定：改名的文件再从盘上读回算一次哈希，记录读回是否与写入字节一致
            h2 = sha256_file(rpath)
            log({'msg': 'resume_hash_recheck', 'step': step, 'readback_matches_write': h2 == h, 'readback': h2[:16]})

    def save_model(step):
        import shutil
        tmp = os.path.join(a.out, 'model.pt.tmp')
        torch.save({k: v.detach().to('cpu') for k, v in model.state_dict().items()}, tmp)
        step_path = os.path.join(a.out, 'model_step%d.pt' % step)
        os.replace(tmp, step_path)
        shutil.copyfile(step_path, os.path.join(a.out, 'model.pt.tmp'))
        os.replace(os.path.join(a.out, 'model.pt.tmp'), os.path.join(a.out, 'model.pt'))
        if a.model == 'pkm' and not getattr(model.mems[0].table, 'persist', '') == 'snapshot':                        # 快照式表的终态由 export_final_tables 落盘，不另存
            # 值表以 bf16 单独保存（4 层共 1.07 GB），供 eval_bpb 与后续 SSD 评测直接加载
            tb_tmp = os.path.join(a.out, 'pkm_tables.pt.tmp')
            tb_bf16 = {str(n_): m_.table.V.detach().to('cpu', dtype=torch.bfloat16) for n_, m_ in enumerate(model.mems)}
            torch.save(tb_bf16, tb_tmp)
            tb_step = os.path.join(a.out, 'pkm_tables_step%d.pt' % step)
            os.replace(tb_tmp, tb_step)
            shutil.copyfile(tb_step, os.path.join(a.out, 'pkm_tables.pt.tmp'))
            os.replace(os.path.join(a.out, 'pkm_tables.pt.tmp'), os.path.join(a.out, 'pkm_tables.pt'))

    max_step = sched_origin + (a.stop_after if a.stop_after > 0 else a.steps)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    perm_cache = {'ep': -1, 'perm': None}

    def batch_idx_for(s_):
        k_ = (s_ - 1 - sched_origin) % steps_per_epoch        # 接着训：新数据从第 0 个窗口排起
        ep_ = (s_ - 1 - sched_origin) // steps_per_epoch
        if ep_ != perm_cache['ep']:
            perm_cache['ep'] = ep_
            perm_cache['perm'] = np.random.default_rng(a.span_seed + ep_).permutation(corpus.total_windows)[:steps_per_epoch * BS].reshape(steps_per_epoch, BS)
        return perm_cache['perm'][k_]

    def fetch_pinned(idx_):
        t_ = corpus.gather(idx_)
        return t_.pin_memory() if DEV == 'cuda' else t_

    t_start, n_done = time.time(), 0
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        fut = pool.submit(fetch_pinned, batch_idx_for(start_step + 1)) if start_step < max_step else None
        for step in range(start_step + 1, max_step + 1):
            win_cpu = fut.result()
            fut = pool.submit(fetch_pinned, batch_idx_for(step + 1)) if step < max_step else None
            sc = lr_scale(step)
            cur = a.lr * sc
            for g in opt.param_groups:
                g['lr'] = cur
            opt.zero_grad(set_to_none=True)
            if a.model == 'sest':
                model.sest_table.zero_grad()
            if a.model == 'pkm':
                model.spm_zero_grad()
            win = win_cpu.to(DEV, non_blocking=True)
            if a.accum > 1 and win.shape[0] % a.accum == 0:
                # 梯度累积：一个 batch 沿批维等分成 accum 份依次前向反向（每份损失除以 accum）。PKM 的行梯度在各份之间自动累加
                # （table._pending），裁剪与 step 仍在累积之后；与整批只差浮点求和顺序。
                mb = win.shape[0] // a.accum
                for s_ in range(a.accum):
                    w_ = win[s_ * mb:(s_ + 1) * mb]
                    with AC:
                        loss_, _ = model.forward_loss(w_[:, :-1], w_[:, 1:])
                    (loss_ / a.accum).backward()
                    if s_ == 0:
                        loss = loss_.detach()
            else:
                with AC:
                    loss, _ = model.forward_loss(win[:, :-1], win[:, 1:])
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if a.model == 'sest':
                model.sest_table.step(lr=a.lr_sest * sc, weight_decay=0.0)
            if a.model == 'pkm':
                model.spm_step(lr=a.lr_pkm * sc, update_aux=((step - sched_origin) <= int(a.steps * 0.90)))
            if a.model == 'cm3' and step <= int(a.steps * 0.90):
                model.update_balance_bias()
            n_done += 1

            if step % 500 == 0 or step == max_step or step == start_step + 1:
                el = time.time() - t_start
                log({'step': step, 'loss': round(loss.item(), 4), 'lr': cur,
                     'ms_step': round(el / max(1, n_done) * 1e3, 1), 'tok_s': round(n_done * BS * L / max(el, 1e-6))})
            if step % a.eval_every == 0 or step == max_step:
                v, pkm_st = eval_len(384, collect_stats=(a.model == 'pkm'))
                ppl = math.exp(v)
                rec = {'step': step, 'val384': round(v, 5), 'ppl384': round(ppl, 4)}
                if pkm_st is not None:
                    rec['pkm'] = pkm_st
                log(rec)
                if ref_ppl is not None and step == a.ref_kill_step and ppl > ref_ppl * a.ref_kill_frac:
                    log({'msg': 'KILLED_BY_GATE', 'step': step, 'ppl384': round(ppl, 4), 'line': round(ref_ppl * a.ref_kill_frac, 4)})
                    open(os.path.join(a.out, 'KILLED_GATE'), 'w').write('step %d ppl384 %.4f > %.4f\n' % (step, ppl, ref_ppl * a.ref_kill_frac))
                    sys.exit(3)
            if (step % a.full_every == 0 or step == max_step) and a.stop_after == 0:
                v384, pkm_st = eval_len(384, collect_stats=(a.model == 'pkm'))
                v1024, _ = eval_len(1024)
                v2048, _ = eval_len(2048)
                rec = {'step': step, 'full': True, 'tokens': step * BS * L, 'ppl384': round(math.exp(v384), 4),
                       'ppl1024': round(math.exp(v1024), 4), 'ppl2048': round(math.exp(v2048), 4),
                       'recall': eval_recall(), 'vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                if pkm_st is not None:
                    rec['pkm'] = pkm_st
                log(rec)
                if a.snapshot_every <= 0 or step % a.snapshot_every == 0 or step == max_step:
                    save_model(step)      # 中途权重快照；默认每次完整评测都存（原行为）。长跑可调稀，续训档（save_resume）不受影响
                if a.model == 'sest':
                    model.sest_table.export_ssd_bin(os.path.join(a.out, 'sest_step%d.bin' % step))
                if a.model == 'pkm' and step == max_step:
                    if getattr(model.mems[0].table, 'persist', '') == 'snapshot':
                        model.export_final_tables(a.out)
                    model.export_ssd_bins(a.out, tag='final')
            if step % a.save_every == 0 or step == max_step:
                save_resume(step)
    finally:
        pool.shutdown(wait=True)
    log({'msg': 'done', 'step': max_step})


if __name__ == '__main__':
    main()
