# -*- coding: utf-8 -*-
"""bench_pkm_ssd.py — 乘积键记忆层 PKM 真实 SSD（非 tmpfs）冷盘 O_DIRECT 随机读延迟与解码测速。

防呆校验：通过解析 /proc/mounts 强制确认测试目录所在挂载点不是 tmpfs / ramfs，避免把内存盘误报为 SSD。
测试两种规模的 bf16 值表裸文件（4 层独立或合并文件，每 token 4 层 × k=8 行 = 32 次随机读）：
  - 537M（训练同规模：4 × 262,144 × 512 × 2B = 1.07 GB，每行 1 KB）
  - 4.29B（外推大规模：4 × 1,048,576 × 1024 × 2B = 8.59 GB，每行 2 KB）
用法：
  纯 NVMe 随机读延迟（无需 GPU）：wsl_venv/bin/python bench_pkm_ssd.py --io_only --scale 537m
  含真实模型解码（需空闲 GPU）：  wsl_venv/bin/python bench_pkm_ssd.py --scale 537m,4.29b
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from spm import AsyncSSDPKMReader  # noqa: E402


def mount_fstype(path):
    """从 /proc/mounts 查路径所属的最长前缀挂载点与文件系统类型，防止把 tmpfs 当 SSD。"""
    p = os.path.realpath(path)
    best = ('', 'unknown', 'unknown')
    with open('/proc/mounts', 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            dev, mnt, fstype = parts[0], parts[1], parts[2]
            if (p == mnt or p.startswith(mnt.rstrip('/') + '/')) and len(mnt) > len(best[0]):
                best = (mnt, fstype, dev)
    return best


def make_table_file(path, total_bytes):
    """快速写入指定字节数的非零真实块（避免稀疏文件空洞造成虚高速度）。"""
    chunk = os.urandom(4 << 20)
    written = 0
    with open(path, 'wb') as f:
        while written < total_bytes:
            n = min(len(chunk), total_bytes - written)
            f.write(chunk if n == len(chunk) else chunk[:n])
            written += n
        f.flush()
        os.fsync(f.fileno())


def bench_io(tmp_dir, label, num_rows_total, row_dim, k_per_tok=32, n_toks=200, workers=8):
    os.makedirs(tmp_dir, exist_ok=True)
    mnt, fstype, dev = mount_fstype(tmp_dir)
    if fstype in ('tmpfs', 'ramfs'):
        raise RuntimeError('Refusing SSD benchmark on %s (%s mounted at %s)!' % (tmp_dir, fstype, mnt))
    fpath = os.path.join(tmp_dir, 'pkm_%s.bin' % label)
    total_bytes = num_rows_total * row_dim * 2
    t0 = time.time()
    make_table_file(fpath, total_bytes)
    t_wr = time.time() - t0
    rng = np.random.default_rng(2024)
    # 预先生成随机行号（模拟每 token 4 层 × 8 行 = 32 次完全随机冷盘读）
    all_rows = torch.from_numpy(rng.integers(0, num_rows_total, size=(n_toks + 20, k_per_tok), dtype=np.int64))
    out = {'label': label, 'mount': mnt, 'fstype': fstype, 'dev': dev,
           'file_gb': round(total_bytes / 1e9, 3), 'write_s': round(t_wr, 2),
           'row_bytes': row_dim * 2, 'reads_per_tok': k_per_tok}
    try:
        for direct in (True, False):
            try:
                rd = AsyncSSDPKMReader(fpath, num_rows_total, row_dim, workers=workers, direct=direct)
            except OSError as e:
                out['direct_%s' % direct] = {'error': str(e)}
                continue
            try:
                # 热身 20 次
                for i in range(20):
                    _ = rd.read_parallel(all_rows[i], device='cpu')
                # 正式测 n_toks 次
                t1 = time.perf_counter()
                for i in range(20, 20 + n_toks):
                    _ = rd.read_parallel(all_rows[i], device='cpu')
                el = time.perf_counter() - t1
                ms_tok = el / n_toks * 1e3
                iops = (n_toks * k_per_tok) / el
                out['direct_%s' % direct] = {'ms_per_tok': round(ms_tok, 3), 'iops': round(iops, 1)}
            finally:
                rd.close()
    finally:
        if os.path.exists(fpath):
            os.remove(fpath)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', default='537m', help='comma-separated: 537m,4.29b')
    ap.add_argument('--locs', default='ext4_sdc,win_e', help='comma-separated: ext4_sdc,win_e')
    ap.add_argument('--toks', type=int, default=200)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='bench_pkm_ssd.json')
    a = ap.parse_args()

    loc_map = {
        'ext4_sdc': '/var/tmp/_pkm_ssd_bench',
        'win_e': '/mnt/e/OpenASH_loom/_pkm_ssd_bench',
    }
    scale_map = {
        '537m': (4 * 262144, 512),     # 1.074 GB, 1 KB/行
        '4.29b': (4 * 1048576, 1024),  # 8.590 GB, 2 KB/行
    }
    results = {}
    for loc in [x.strip() for x in a.locs.split(',') if x.strip()]:
        for sc in [x.strip() for x in a.scale.split(',') if x.strip()]:
            nrows, rdim = scale_map[sc]
            key = '%s_%s' % (loc, sc)
            r = bench_io(loc_map[loc], key, nrows, rdim, k_per_tok=32, n_toks=a.toks, workers=a.workers)
            results[key] = r
            d_on = r.get('direct_True', {})
            d_off = r.get('direct_False', {})
            print('[%-15s | %s on %s] %.2f GB | O_DIRECT: %s ms/tok (%s IOPS) | buffered: %s ms/tok' % (
                key, r['fstype'], r['dev'], r['file_gb'],
                d_on.get('ms_per_tok', d_on.get('error')), d_on.get('iops', '-'),
                d_off.get('ms_per_tok', d_off.get('error'))), flush=True)
            shutil.rmtree(loc_map[loc], ignore_errors=True)
    open(a.out, 'w', encoding='utf-8').write(json.dumps(results, ensure_ascii=False, indent=2))
    print('PKM SSD IO BENCH DONE -> %s' % a.out)


if __name__ == '__main__':
    main()
