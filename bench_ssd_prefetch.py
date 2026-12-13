# -*- coding: utf-8 -*-
"""bench_ssd_prefetch.py — OpenASH-SSD 阶段一真实 NVMe 冷缓存异步预取推理测速基准。
目的：诚实测量绕过操作系统页缓存（O_DIRECT 4KB 对齐读取）下，把 1B（2 GB 真实训练表）与 10B（20 GB 裸表文件）
放在真实 NVMe SSD 上时，单步生成（batch=1）与短块前向（batch=1, T=64）的真实延迟、显存占用与 tok/s，并对比：
  1) 纯 GM-6（106M，全显存基线）
  2) GM-6 + S-EST 1B（2 GB 真实 NVMe 文件，同步阻塞读 vs Layer 0 前异步预取）
  3) GM-6 + S-EST 10B（20 GB 真实 NVMe 文件，O_DIRECT 冷读 + Layer 0 前异步预取；测完清理临时 20 GB 文件）
输出 bench_ssd_prefetch.out 与 bench_ssd_prefetch.json。"""
import json
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from gdn_sest import GDNSESTWrapper                                # noqa: E402
from s_est_table import sest_hashes                                # noqa: E402


class DirectNVMeReader:
    """绕过 Linux 页缓存的 O_DIRECT 4KB 页对齐异步 NVMe 读取器（每行 256 字节，读取所在 4KB 扇区再切出精确行）。
    若底层文件系统（如 WSL virtiofs/9p）拒绝 O_DIRECT，自动如实报告并回退 posix_fadvise(DONTNEED) + pread。"""

    def __init__(self, bin_path: str, num_rows: int, row_dim: int = 128, dtype=torch.bfloat16, workers: int = 4):
        self.bin_path = bin_path
        self.num_rows = int(num_rows)
        self.row_dim = int(row_dim)
        self.dtype = dtype
        self.row_bytes = self.row_dim * torch.empty((), dtype=dtype).element_size()
        self.mode = 'O_DIRECT'
        try:
            self.fd = os.open(bin_path, os.O_RDONLY | getattr(os, 'O_DIRECT', 0))
            # verify a 4KB aligned read works on this filesystem
            m = mmap.mmap(-1, 4096)
            os.pread(self.fd, 4096, 0)
            m.close()
        except OSError:
            self.mode = 'pread+fadvise_DONTNEED'
            self.fd = os.open(bin_path, os.O_RDONLY)
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def _read_one_direct(self, ridx: int) -> bytes:
        byte_off = int(ridx) * self.row_bytes
        page_off = (byte_off // 4096) * 4096
        inner = byte_off - page_off
        if self.mode == 'O_DIRECT':
            # Python's os.pread allocates an unaligned buffer on some builds; use mmap-backed aligned buffer via preadv if needed
            try:
                buf = mmap.mmap(-1, 4096)
                os.preadv(self.fd, [buf], page_off)
                data = buf[inner:inner + self.row_bytes]
                buf.close()
                return data
            except OSError:
                pass
        data = os.pread(self.fd, self.row_bytes, byte_off)
        if hasattr(os, 'posix_fadvise'):
            try:
                os.posix_fadvise(self.fd, page_off, 4096, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return data

    def _read_rows(self, indices_list):
        rb = self.row_bytes
        out = bytearray(len(indices_list) * rb)
        mv = memoryview(out)
        for i, ridx in enumerate(indices_list):
            mv[i * rb:(i + 1) * rb] = self._read_one_direct(ridx)
        return torch.frombuffer(out, dtype=torch.uint8).view(self.dtype).view(len(indices_list), self.row_dim).clone()

    def prefetch_async(self, flat_idx_cpu):
        uniq, inv = torch.unique(flat_idx_cpu, return_inverse=True)
        fut = self.pool.submit(self._read_rows, uniq.tolist())
        return fut, inv

    def finish(self, handle, device='cuda'):
        fut, inv = handle
        rows = fut.result()
        if str(device).startswith('cuda'):
            rows = rows.to(device, non_blocking=True)
            inv = inv.to(device, non_blocking=True)
        return rows.index_select(0, inv)

    def read_sync(self, flat_idx_cpu, device='cuda'):
        h = self.prefetch_async(flat_idx_cpu)
        return self.finish(h, device=device)

    def close(self):
        self.pool.shutdown(wait=True)
        os.close(self.fd)


def bench_model_decode(model, ids_seq, steps=80, warmup=15, sync_ssd=False):
    """测量 batch=1 逐 token 前向（模拟真实交互解码：用 T=128 上下文滚动或单步计算骨架，量真实 NVMe 预取重叠收益）。"""
    AC = torch.autocast('cuda', dtype=torch.bfloat16)
    model.eval()
    # 用 T=128 窗口（模拟中等上下文单步/短块前向；逐 token 4 次 4KB 查表）
    # 同时测量单 token 查表 + 全模型单步延迟（bs=1, T=1，直接量每步 1 次 NVMe 4-row 预取能否完全藏进前两层！）
    res = {}
    for T_ in (1, 64):
        seq = ids_seq[:, :T_].cuda()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(warmup):
                if sync_ssd and model.ssd_reader is not None:
                    # 强制同步模式：等读完再进 Layer 0（对照异步预取的收益）
                    h_idx = sest_hashes(seq, model.sest_rows).reshape(-1).cpu()
                    rows = model.ssd_reader.read_sync(h_idx, device='cuda').view(1, T_, 4, model.row_dim)
                    model._sest_ctx['rows_4'] = rows
                    model._sest_ctx['async_handle'] = None
                    model._sest_ctx['active'] = True
                    with AC:
                        model.model(input_ids=seq, mem_ids=seq)
                    model._clear_sest()
                else:
                    with AC:
                        model(seq)
            torch.cuda.synchronize()
            t0 = time.time()
            for it in range(steps):
                # 每步换随机 token id，防止命中同一 NVMe 扇区/缓存
                seq_i = (seq + it * 131) % 23000 + 1
                if sync_ssd and model.ssd_reader is not None:
                    h_idx = sest_hashes(seq_i, model.sest_rows).reshape(-1).cpu()
                    rows = model.ssd_reader.read_sync(h_idx, device='cuda').view(1, T_, 4, model.row_dim)
                    model._sest_ctx['rows_4'] = rows
                    model._sest_ctx['async_handle'] = None
                    model._sest_ctx['active'] = True
                    with AC:
                        model.model(input_ids=seq_i, mem_ids=seq_i)
                    model._clear_sest()
                else:
                    with AC:
                        model(seq_i)
            torch.cuda.synchronize()
            ms = (time.time() - t0) / steps * 1e3
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            res['T%d_ms' % T_] = round(ms, 3)
            res['T%d_vram_gb' % T_] = round(vram_gb, 3)
    return res


def main():
    bin_1b = sys.argv[1] if len(sys.argv) > 1 else '/mnt/e/OpenASH_loom/sest_scale/sest_1b/sest_table.bin'
    pt_1b = sys.argv[2] if len(sys.argv) > 2 else '/mnt/e/OpenASH_loom/sest_scale/sest_1b/model.pt'
    rows_1b = 7_864_320
    rows_10b = 78_643_200            # 10.07B params = 20.13 GB bf16 file on NVMe!
    bin_10b = '/mnt/e/OpenASH_loom/sest_scale/_tmp_sest_10b.bin'

    torch.manual_seed(0)
    ids_seq = torch.randint(1, 23000, (1, 128))
    results = {}

    # 1) Pure GM-6 (106M VRAM baseline)
    m0 = GDNSESTWrapper(sest_rows=0, init_seed=2024).cuda()
    r0 = bench_model_decode(m0, ids_seq)
    results['gm6_vram_only'] = r0
    print('1) 纯 GM-6 (106M 全显存)              | T=1: %6.2f ms (%.0f tok/s) | T=64: %6.2f ms | VRAM %.2f GB' % (
        r0['T1_ms'], 1000.0 / r0['T1_ms'], r0['T64_ms'], r0['T1_vram_gb']), flush=True)
    del m0; torch.cuda.empty_cache()

    # 2) GM-6 + S-EST 1B (2.01 GB real trained NVMe file): sync vs async
    if not os.path.exists(bin_1b):
        raise SystemExit('missing trained 1B table bin: ' + bin_1b)
    m1 = GDNSESTWrapper(sest_rows=rows_1b, init_seed=2024)
    # 推理期彻底释放主机 RAM 里的 6 GB 训练表，只走 NVMe SSD！
    m1.sest_table = None
    if os.path.exists(pt_1b):
        m1.load_gpu_weights(pt_1b)
    m1 = m1.cuda()
    rd1 = DirectNVMeReader(bin_1b, num_rows=rows_1b, row_dim=128, dtype=torch.bfloat16, workers=4)
    m1.ssd_reader = rd1; m1._sest_ctx['ssd_reader'] = rd1
    r1_sync = bench_model_decode(m1, ids_seq, sync_ssd=True)
    r1_async = bench_model_decode(m1, ids_seq, sync_ssd=False)
    r1_sync['io_mode'] = rd1.mode; r1_async['io_mode'] = rd1.mode
    results['sest_1b_nvme_sync'] = r1_sync
    results['sest_1b_nvme_async'] = r1_async
    print('2a) GM-6 + S-EST 1B (2GB NVMe 同步读) | T=1: %6.2f ms (%+.1f%%) | T=64: %6.2f ms | VRAM %.2f GB | mode=%s' % (
        r1_sync['T1_ms'], (r1_sync['T1_ms'] / r0['T1_ms'] - 1) * 100, r1_sync['T64_ms'], r1_sync['T1_vram_gb'], rd1.mode), flush=True)
    print('2b) GM-6 + S-EST 1B (2GB NVMe 异步)   | T=1: %6.2f ms (%+.1f%%) | T=64: %6.2f ms | VRAM %.2f GB | mode=%s' % (
        r1_async['T1_ms'], (r1_async['T1_ms'] / r0['T1_ms'] - 1) * 100, r1_async['T64_ms'], r1_async['T1_vram_gb'], rd1.mode), flush=True)
    rd1.close(); del m1; torch.cuda.empty_cache()

    # 3) GM-6 + S-EST 10B (20.13 GB real allocated file on NVMe! Filled with finite bf16 N(0,0.02) bytes, deleted after benchmark)
    print('--- 正在 E: 盘分配 20.1 GB (10B 参数) 裸表文件做真冷盘测速... ---', flush=True)
    try:
        chunk_16m = (torch.randn(8 * 1024 * 1024, dtype=torch.float32) * 0.02).to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
        total_b = rows_10b * 256
        with open(bin_10b, 'wb') as f:
            rem = total_b
            while rem > 0:
                w = min(rem, len(chunk_16m))
                f.write(chunk_16m[:w])
                rem -= w
            f.flush()
            os.fsync(f.fileno())
        m10 = GDNSESTWrapper(sest_rows=rows_10b, init_seed=2024)
        m10.sest_table = None
        m10 = m10.cuda()
        rd10 = DirectNVMeReader(bin_10b, num_rows=rows_10b, row_dim=128, dtype=torch.bfloat16, workers=4)
        m10.ssd_reader = rd10; m10._sest_ctx['ssd_reader'] = rd10
        r10_sync = bench_model_decode(m10, ids_seq, sync_ssd=True)
        r10_async = bench_model_decode(m10, ids_seq, sync_ssd=False)
        r10_sync['io_mode'] = rd10.mode; r10_async['io_mode'] = rd10.mode
        results['sest_10b_nvme_sync'] = r10_sync
        results['sest_10b_nvme_async'] = r10_async
        print('3a) GM-6 + S-EST 10B (20GB NVMe 同步) | T=1: %6.2f ms (%+.1f%%) | T=64: %6.2f ms | VRAM %.2f GB | mode=%s' % (
            r10_sync['T1_ms'], (r10_sync['T1_ms'] / r0['T1_ms'] - 1) * 100, r10_sync['T64_ms'], r10_sync['T1_vram_gb'], rd10.mode), flush=True)
        print('3b) GM-6 + S-EST 10B (20GB NVMe 异步) | T=1: %6.2f ms (%+.1f%%) | T=64: %6.2f ms | VRAM %.2f GB | mode=%s' % (
            r10_async['T1_ms'], (r10_async['T1_ms'] / r0['T1_ms'] - 1) * 100, r10_async['T64_ms'], r10_async['T1_vram_gb'], rd10.mode), flush=True)
        rd10.close(); del m10; torch.cuda.empty_cache()
    finally:
        if os.path.exists(bin_10b):
            os.remove(bin_10b)

    open('bench_ssd_prefetch.json', 'w', encoding='utf-8').write(json.dumps(results, ensure_ascii=False, indent=2))
    print('SSD PREFETCH BENCH DONE')


if __name__ == '__main__':
    main()
