# -*- coding: utf-8 -*-
"""bench_cm_ssd.py — OpenASH-SSD 阶段二真实冷盘 O_DIRECT 双缓冲异步块流式生成测速基准。
模拟真实 10-chunk 连续生成（10 chunks × 32 tokens = 320 个逐 token 解码步，batch=1）：
  - 在每个 chunk 的第 16 个 token（提前半块！）由路由器选出下一个 chunk 的大专家 e_next，
    后台线程立即发 1 次 18.87 MB 连续 O_DIRECT 冷读 → 独立 CUDA stream 拷贝进非活跃 GPU 双缓冲槽；
  - 后半块 16 个 token 继续全速生成；到下一 chunk 第 0 个 token 时微秒级切换指针！
同场对比（同时在 /tmp 原生 Linux ext4 NVMe 与 /mnt/e Windows NVMe virtiofs 两侧实测）：
  1) 纯 GM-6（106M 全显存基线）
  2) CM-MoE E=64（710M 总参数，1.21 GB 真实训练裸文件，冷 O_DIRECT 同步阻塞 vs 提前半块双缓冲异步）
  3) CM-MoE E=512（4.94B 总参数，9.66 GB 真实冷裸文件，同步阻塞 vs 提前半块双缓冲异步；GPU 仅占 2×18.87=37.7 MB 双缓冲！）
输出 bench_cm_ssd.out 与 bench_cm_ssd.json。"""
import json
import os
import shutil
import sys
import time

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from cm_moe import GDNCMMoEWrapper, AsyncChunkExpertStreamer       # noqa: E402


def bench_streaming(model, streamer, num_chunks=10, chunk_size=32, lookahead=16, mode='async'):
    """模拟 10 chunk × 32 token 连续生成，实测端到端总耗时、ms/token、tok/s 与推理峰值显存。"""
    AC = torch.autocast('cuda', dtype=torch.bfloat16)
    model.eval()
    E = streamer.E if streamer is not None else 0
    tok = torch.tensor([[1234]], dtype=torch.long, device='cuda')
    # warmup 2 chunks
    with torch.no_grad():
        if streamer is not None:
            model._cm_ctx['mode'] = 'ssd_double_buf'
            model._cm_ctx['active_buf'] = streamer.load_sync(0)
            model._cm_ctx['active_weight'] = 0.8
        for _ in range(16):
            with AC:
                model.model(input_ids=tok, mem_ids=tok)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Deterministic varied expert sequence across chunks (no consecutive repeats -> forces true cold SSD read every chunk!)
    expert_seq = [(c * 37 + 13) % max(1, E) for c in range(num_chunks + 1)]
    t_start = time.time()
    fut = None
    with torch.no_grad():
        if streamer is not None:
            model._cm_ctx['mode'] = 'ssd_double_buf'
            model._cm_ctx['active_buf'] = streamer.load_sync(expert_seq[0])
            model._cm_ctx['active_weight'] = 0.85
        for c in range(num_chunks):
            for t in range(chunk_size):
                # 提前半块（第 chunk_size - lookahead 个 token）触发下一块异步预加载！
                if streamer is not None and mode == 'async' and t == (chunk_size - lookahead) and (c + 1) < num_chunks:
                    fut = streamer.prefetch_async(expert_seq[c + 1])
                with AC:
                    model.model(input_ids=tok, mem_ids=tok)
            # Chunk 边界切换大专家
            if streamer is not None and (c + 1) < num_chunks:
                if mode == 'async':
                    model._cm_ctx['active_buf'] = streamer.swap_to_prefetched(fut)
                    fut = None
                else:
                    model._cm_ctx['active_buf'] = streamer.load_sync(expert_seq[c + 1])
    torch.cuda.synchronize()
    total_s = time.time() - t_start
    total_toks = num_chunks * chunk_size
    ms_tok = total_s / total_toks * 1e3
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    if streamer is not None:
        model._cm_ctx['mode'] = 'off'
        model._cm_ctx['active_buf'] = None
    return {'ms_per_tok': round(ms_tok, 3), 'tok_per_s': round(1000.0 / ms_tok, 1),
            'total_s': round(total_s, 3), 'vram_gb': round(vram_gb, 3)}


def make_512_file(src_64_bin, dst_512_bin):
    """用真实训练的 64 专家裸文件平铺 8 份，生成真实 512 专家（4.94B 参数 = 9.66 GB）冷盘测试文件。"""
    with open(dst_512_bin, 'wb') as out:
        for _ in range(8):
            with open(src_64_bin, 'rb') as inp:
                shutil.copyfileobj(inp, out, length=16 * 1024 * 1024)
        out.flush()
        os.fsync(out.fileno())


def main():
    bin_64 = sys.argv[1] if len(sys.argv) > 1 else '/mnt/e/OpenASH_loom/cm_scale/cm_64/cm_experts.bin'
    assert os.path.exists(bin_64), 'missing trained 64-expert bin: ' + bin_64
    res = {}

    # 1) Pure GM-6 (106M all VRAM)
    m0 = GDNCMMoEWrapper(num_experts=0, init_seed=2024).cuda()
    r0 = bench_streaming(m0, None, num_chunks=10, chunk_size=32, mode='vram')
    res['gm6_106m_vram'] = r0
    print('1) 纯 GM-6 (106M 全显存基线)                | %6.2f ms/tok (%5.1f tok/s) | VRAM %.2f GB' % (
        r0['ms_per_tok'], r0['tok_per_s'], r0['vram_gb']), flush=True)
    del m0; torch.cuda.empty_cache()

    # Build lightweight streaming model (alloc_experts=False -> ZERO expert table in GPU VRAM, only 2x18.87MB double buffer!)
    m_stream = GDNCMMoEWrapper(num_experts=64, expert_inter=1024, init_seed=2024, alloc_experts=False).cuda()

    # 2) Test on /mnt/e (Windows NVMe via WSL virtiofs) AND /tmp (native Linux ext4 NVMe)
    for loc_tag, tmp_dir in (('ext4_nvme', '/tmp/_cm_bench'), ('win_virtiofs', '/mnt/e/OpenASH_loom/cm_scale/_tmp_bench')):
        os.makedirs(tmp_dir, exist_ok=True)
        p64 = os.path.join(tmp_dir, 'cm64.bin')
        p512 = os.path.join(tmp_dir, 'cm512.bin')
        try:
            shutil.copyfile(bin_64, p64)
            st64 = AsyncChunkExpertStreamer(p64, num_experts=64, hidden_size=768, expert_inter=1024)
            r64_sync = bench_streaming(m_stream, st64, num_chunks=10, chunk_size=32, mode='sync')
            r64_async = bench_streaming(m_stream, st64, num_chunks=10, chunk_size=32, mode='async')
            r64_sync['io_mode'] = st64.mode; r64_async['io_mode'] = st64.mode
            st64.close()
            res[f'{loc_tag}_64e_710m_sync'] = r64_sync
            res[f'{loc_tag}_64e_710m_async'] = r64_async
            print('2a) [%s] CM-MoE 64专家 710M (1.2GB 同步) | %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r64_sync['ms_per_tok'], (r64_sync['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r64_sync['vram_gb'], r64_sync['io_mode']), flush=True)
            print('2b) [%s] CM-MoE 64专家 710M (1.2GB 异步) | %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r64_async['ms_per_tok'], (r64_async['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r64_async['vram_gb'], r64_async['io_mode']), flush=True)

            # 512 experts = 4.94B total params = 9.66 GB on NVMe!
            make_512_file(p64, p512)
            st512 = AsyncChunkExpertStreamer(p512, num_experts=512, hidden_size=768, expert_inter=1024)
            r512_sync = bench_streaming(m_stream, st512, num_chunks=10, chunk_size=32, mode='sync')
            r512_async = bench_streaming(m_stream, st512, num_chunks=10, chunk_size=32, mode='async')
            r512_sync['io_mode'] = st512.mode; r512_async['io_mode'] = st512.mode
            st512.close()
            res[f'{loc_tag}_512e_4.94b_sync'] = r512_sync
            res[f'{loc_tag}_512e_4.94b_async'] = r512_async
            print('3a) [%s] CM-MoE 512专家 4.94B (9.7GB 同步)| %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r512_sync['ms_per_tok'], (r512_sync['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r512_sync['vram_gb'], r512_sync['io_mode']), flush=True)
            print('3b) [%s] CM-MoE 512专家 4.94B (9.7GB 异步)| %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r512_async['ms_per_tok'], (r512_async['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r512_async['vram_gb'], r512_async['io_mode']), flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    open('bench_cm_ssd.json', 'w', encoding='utf-8').write(json.dumps(res, ensure_ascii=False, indent=2))
    print('CM SSD STREAMING BENCH DONE')


if __name__ == '__main__':
    main()
