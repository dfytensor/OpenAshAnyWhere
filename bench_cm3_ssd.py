# -*- coding: utf-8 -*-
"""bench_cm3_ssd.py — OpenASH-SSD 阶段二 v3（等 FLOPs 拆分 + 归一化 Top-1 路由 w≡1）冷盘 O_DIRECT 10-chunk × 32 tok 双缓冲流式生成测速。"""
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from cm_moe_v3 import GDNCMMoEV3Wrapper                            # noqa: E402
from cm_moe import AsyncChunkExpertStreamer                        # noqa: E402
from bench_cm_ssd import bench_streaming, make_512_file            # noqa: E402


def main():
    bin_64 = sys.argv[1] if len(sys.argv) > 1 else '/mnt/e/OpenASH_loom/cm3_scale/cm3_64/cm_experts.bin'
    assert os.path.exists(bin_64), 'missing trained 64-expert bin: ' + bin_64
    res = {}

    m0 = GDNCMMoEV3Wrapper(num_experts=0, init_seed=2024).cuda()
    r0 = bench_streaming(m0, None, num_chunks=10, chunk_size=32, mode='vram')
    res['gm6_106m_vram'] = r0
    print('1) 纯 GM-6 (106M 全显存基线)                      | %6.2f ms/tok (%5.1f tok/s) | VRAM %.2f GB' % (
        r0['ms_per_tok'], r0['tok_per_s'], r0['vram_gb']), flush=True)
    del m0
    torch.cuda.empty_cache()

    m_stream = GDNCMMoEV3Wrapper(num_experts=64, shared_inter=1024, expert_inter=1024, init_seed=2024, alloc_experts=False).cuda()

    for loc_tag, tmp_dir in (('ext4_nvme', '/tmp/_cm3_bench'), ('win_virtiofs', '/mnt/e/OpenASH_loom/cm3_scale/_tmp_bench')):
        os.makedirs(tmp_dir, exist_ok=True)
        p64 = os.path.join(tmp_dir, 'cm64.bin')
        p512 = os.path.join(tmp_dir, 'cm512.bin')
        try:
            shutil.copyfile(bin_64, p64)
            st64 = AsyncChunkExpertStreamer(p64, num_experts=64, hidden_size=768, expert_inter=1024)
            r64_sync = bench_streaming(m_stream, st64, num_chunks=10, chunk_size=32, mode='sync')
            r64_async = bench_streaming(m_stream, st64, num_chunks=10, chunk_size=32, mode='async')
            r64_sync['io_mode'] = st64.mode
            r64_async['io_mode'] = st64.mode
            st64.close()
            res['%s_64e_701m_sync' % loc_tag] = r64_sync
            res['%s_64e_701m_async' % loc_tag] = r64_async
            print('2a) [%s] CM3 64专家  701M (1.2GB 同步) | %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r64_sync['ms_per_tok'], (r64_sync['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r64_sync['vram_gb'], r64_sync['io_mode']), flush=True)
            print('2b) [%s] CM3 64专家  701M (1.2GB 异步) | %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r64_async['ms_per_tok'], (r64_async['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r64_async['vram_gb'], r64_async['io_mode']), flush=True)

            make_512_file(p64, p512)
            st512 = AsyncChunkExpertStreamer(p512, num_experts=512, hidden_size=768, expert_inter=1024)
            r512_sync = bench_streaming(m_stream, st512, num_chunks=10, chunk_size=32, mode='sync')
            r512_async = bench_streaming(m_stream, st512, num_chunks=10, chunk_size=32, mode='async')
            r512_sync['io_mode'] = st512.mode
            r512_async['io_mode'] = st512.mode
            st512.close()
            res['%s_512e_4.93b_sync' % loc_tag] = r512_sync
            res['%s_512e_4.93b_async' % loc_tag] = r512_async
            print('3a) [%s] CM3 512专家 4.93B (9.7GB 同步)| %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r512_sync['ms_per_tok'], (r512_sync['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r512_sync['vram_gb'], r512_sync['io_mode']), flush=True)
            print('3b) [%s] CM3 512专家 4.93B (9.7GB 异步)| %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r512_async['ms_per_tok'], (r512_async['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r512_async['vram_gb'], r512_async['io_mode']), flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    open('bench_cm3_ssd.json', 'w', encoding='utf-8').write(json.dumps(res, ensure_ascii=False, indent=2))
    print('CM3 SSD STREAMING BENCH DONE')


if __name__ == '__main__':
    main()
