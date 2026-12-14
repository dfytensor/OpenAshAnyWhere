# -*- coding: utf-8 -*-
"""bench_cm3_real_ssd.py — 真物理盘（强制 /proc/mounts 校验非 tmpfs：/var/tmp on /dev/sdc ext4 与 /mnt/e NTFS/9P）
上的 CM-MoE v3（等 FLOPs 1024 共享 + 1024 大专家，活跃 106.3M / 总 4.93B）冷盘 O_DIRECT 双缓冲测速。
从已训练完的 cm3_16/model.pt 导出 16 专家权重拼成 64（1.21 GB）与 512 专家（9.66 GB），不修改任何已跟踪源码。
"""
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from cm_moe_v3 import GDNCMMoEV3Wrapper  # noqa: E402
from cm_moe import AsyncChunkExpertStreamer  # noqa: E402
from bench_cm_ssd import bench_streaming  # noqa: E402
from bench_pkm_ssd import mount_fstype  # noqa: E402


def export_tiled_bin(m16, path, target_experts):
    """把 16 专家权重按 bf16 裸格式重复拼接为 target_experts（64 或 512）个专家的真实非稀疏大文件。"""
    tmp16 = path + '.e16'
    m16.export_experts_ssd_bin(tmp16)
    e16_bytes = os.path.getsize(tmp16)
    reps = target_experts // 16
    assert target_experts % 16 == 0
    with open(tmp16, 'rb') as fin, open(path, 'wb') as fout:
        for _ in range(reps):
            fin.seek(0)
            shutil.copyfileobj(fin, fout, length=16 << 20)
        fout.flush()
        os.fsync(fout.fileno())
    os.remove(tmp16)
    assert os.path.getsize(path) == e16_bytes * reps


def main():
    ckpt = '/mnt/e/OpenASH_loom/cm3_scale/cm3_16/model.pt'
    assert os.path.exists(ckpt), 'missing ' + ckpt
    res = {}

    m0 = GDNCMMoEV3Wrapper(num_experts=0, init_seed=2024).cuda()
    r0 = bench_streaming(m0, None, num_chunks=10, chunk_size=32, mode='vram')
    res['gm6_106m_vram'] = r0
    print('1) 纯 GM-6 (106M 全显存基线)                         | %6.2f ms/tok (%5.1f tok/s) | VRAM %.2f GB' % (
        r0['ms_per_tok'], r0['tok_per_s'], r0['vram_gb']), flush=True)
    del m0
    torch.cuda.empty_cache()

    m16 = GDNCMMoEV3Wrapper(num_experts=16, shared_inter=1024, expert_inter=1024, init_seed=2024)
    m16.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)

    m_stream = GDNCMMoEV3Wrapper(num_experts=64, shared_inter=1024, expert_inter=1024, init_seed=2024, alloc_experts=False).cuda()

    for loc_tag, tmp_dir in (('real_ext4_sdc', '/var/tmp/_cm3_real_ssd'), ('real_win_e', '/mnt/e/OpenASH_loom/cm3_scale/_tmp_real_ssd')):
        os.makedirs(tmp_dir, exist_ok=True)
        mnt, fstype, dev = mount_fstype(tmp_dir)
        if fstype in ('tmpfs', 'ramfs'):
            raise RuntimeError('Refusing SSD bench on %s (%s)' % (tmp_dir, fstype))
        print('--- location %s: %s (fstype=%s dev=%s mnt=%s) ---' % (loc_tag, tmp_dir, fstype, dev, mnt), flush=True)
        p64 = os.path.join(tmp_dir, 'cm64.bin')
        p512 = os.path.join(tmp_dir, 'cm512.bin')
        try:
            export_tiled_bin(m16, p64, 64)
            st64 = AsyncChunkExpertStreamer(p64, num_experts=64, hidden_size=768, expert_inter=1024)
            r64_sync = bench_streaming(m_stream, st64, num_chunks=10, chunk_size=32, mode='sync')
            r64_async = bench_streaming(m_stream, st64, num_chunks=10, chunk_size=32, mode='async')
            for r_ in (r64_sync, r64_async):
                r_.update({'io_mode': st64.mode, 'fstype': fstype, 'dev': dev, 'file_gb': round(os.path.getsize(p64) / 1e9, 3)})
            st64.close()
            res['%s_64e_701m_sync' % loc_tag] = r64_sync
            res['%s_64e_701m_async' % loc_tag] = r64_async
            print('2a) [%s] CM3-64E 701M (%.2fGB 同步)  | %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r64_sync['file_gb'], r64_sync['ms_per_tok'], (r64_sync['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r64_sync['vram_gb'], r64_sync['io_mode']), flush=True)
            print('2b) [%s] CM3-64E 701M (%.2fGB 异步)  | %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r64_async['file_gb'], r64_async['ms_per_tok'], (r64_async['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r64_async['vram_gb'], r64_async['io_mode']), flush=True)

            export_tiled_bin(m16, p512, 512)
            st512 = AsyncChunkExpertStreamer(p512, num_experts=512, hidden_size=768, expert_inter=1024)
            r512_sync = bench_streaming(m_stream, st512, num_chunks=10, chunk_size=32, mode='sync')
            r512_async = bench_streaming(m_stream, st512, num_chunks=10, chunk_size=32, mode='async')
            for r_ in (r512_sync, r512_async):
                r_.update({'io_mode': st512.mode, 'fstype': fstype, 'dev': dev, 'file_gb': round(os.path.getsize(p512) / 1e9, 3)})
            st512.close()
            res['%s_512e_4.93b_sync' % loc_tag] = r512_sync
            res['%s_512e_4.93b_async' % loc_tag] = r512_async
            print('3a) [%s] CM3-512E 4.93B (%.2fGB 同步)| %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r512_sync['file_gb'], r512_sync['ms_per_tok'], (r512_sync['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r512_sync['vram_gb'], r512_sync['io_mode']), flush=True)
            print('3b) [%s] CM3-512E 4.93B (%.2fGB 异步)| %6.2f ms/tok (%+5.1f%%) | VRAM %.2f GB | %s' % (
                loc_tag, r512_async['file_gb'], r512_async['ms_per_tok'], (r512_async['ms_per_tok'] / r0['ms_per_tok'] - 1) * 100, r512_async['vram_gb'], r512_async['io_mode']), flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    open('/mnt/f/OpenASH2605/bench_cm3_ssd.json', 'w', encoding='utf-8').write(json.dumps(res, ensure_ascii=False, indent=2))
    print('CM3 REAL SSD BENCH DONE')


if __name__ == '__main__':
    main()
