# -*- coding: utf-8 -*-
"""fastdata.py — 训练数据缓存的快速加载（启动约 14 分钟 → 约 2 分钟），完整性不降级

背景：原路径 = zipfile 全量 CRC（约 4 分钟，127 万个成员经 WSL 9p 挂载）+ torch.load 逐成员读取
（约 10 分钟）。期间 GPU 空闲。

做法：
  首次：对源 zip 做全量 CRC → 展开成单个连续 int64 张量（与原路径 torch.cat([d.long() ...]) 逐位相同）
        → 存为 flat 文件 → 回读做 torch.equal 验证 → 记录 {源路径: size, mtime_ns, zip_sha256}
        → {flat 路径, flat_sha256, numel}
  之后：按 (路径, 大小, mtime) 找到 flat → 对 flat 文件做整文件 SHA-256 并比对 → 单张量顺序读取

完整性保证：实际被加载的文件每次启动都做整文件哈希，失败即拒载（ckpt_guard 的 fail-closed 语义不变）。
不能只看 mtime：F: 盘 2026-11-26 的静默损坏就是 mtime 不变的比特翻转。

用法：
  from fastdata import load_stream
  stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt')   # CPU int64
"""
import hashlib
import json
import os
import time

import torch

CACHE_DIR = os.environ.get('FASTDATA_DIR', '/mnt/e/OpenASH_loom/fastdata')
INDEX = os.path.join(CACHE_DIR, 'index.json')


def file_sha256(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb', buffering=0) as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def raw_sha256(stream):
    """对实际加载进内存的张量字节做哈希（不经磁盘）。
    2026-12-01 加：此前只校验"做文件哈希的那次读"，而随后的 torch.load 是另一次读取——两次读到的不一致时门拦不住。
    """
    h = hashlib.sha256()
    h.update(stream.contiguous().numpy())
    return h.hexdigest()


def _load_index():
    if os.path.exists(INDEX):
        with open(INDEX, encoding='utf-8') as f:
            return json.load(f)
    return {}


def _save_index(idx):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = INDEX + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(idx, f, indent=1)
    os.replace(tmp, INDEX)


def build(zip_path):
    """一次性：全量 CRC + 展开为 flat（回读逐位验证）"""
    from ckpt_guard import assert_zip_integrity
    t0 = time.time()
    n = assert_zip_integrity(zip_path, 'training data cache')
    t1 = time.time()
    raw = torch.load(zip_path, map_location='cpu', weights_only=True)
    stream = torch.cat([d.long() for d in raw])
    del raw
    t2 = time.time()
    os.makedirs(CACHE_DIR, exist_ok=True)
    zsha = file_sha256(zip_path)
    flat = os.path.join(CACHE_DIR, 'stream_%s.pt' % zsha[:16])
    tmp = flat + '.tmp'
    torch.save(stream.contiguous(), tmp)
    os.replace(tmp, flat)
    t3 = time.time()
    back = torch.load(flat, map_location='cpu', weights_only=True)
    if not (back.dtype == stream.dtype and back.shape == stream.shape and torch.equal(back, stream)):
        os.remove(flat)
        raise RuntimeError('[fastdata] flat cache round-trip mismatch - cache deleted, source unchanged')
    del back
    fsha = file_sha256(flat)
    st = os.stat(zip_path)
    idx = _load_index()
    idx[os.path.abspath(zip_path)] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, zip_sha256=zsha,
                                          flat=flat, flat_sha256=fsha, numel=int(stream.numel()), members=n,
                                          raw_sha256=raw_sha256(stream))
    _save_index(idx)
    print('[fastdata] built flat cache in %.0fs (crc %.0fs | zip load %.0fs | save+verify+hash %.0fs): %s'
          ' (%d tokens)' % (time.time() - t0, t1 - t0, t2 - t1, time.time() - t2, flat, stream.numel()), flush=True)
    return stream


def load_stream(zip_path):
    """返回与 torch.cat([d.long() for d in torch.load(zip_path)]) 逐位相同的 CPU int64 张量"""
    key = os.path.abspath(zip_path)
    st = os.stat(zip_path)
    idx = _load_index()
    ent = idx.get(key)
    t0 = time.time()
    if ent and ent.get('size') == st.st_size and ent.get('mtime_ns') == st.st_mtime_ns \
            and os.path.exists(ent['flat']):
        fsha = file_sha256(ent['flat'])
        th = time.time() - t0
        if fsha != ent['flat_sha256']:
            # 2026-12-02：本机的缓存文件两次在 mtime 不变的情况下内容改变（单比特翻转簇）。
            #   不再只报错：把坏文件改名隔离（保留取证），从源 zip（全量 CRC）重建。
            bad = ent['flat'] + '.CORRUPT_' + time.strftime('%Y%m%d_%H%M%S')
            os.replace(ent['flat'], bad)
            del idx[key]
            _save_index(idx)
            print('[fastdata] INTEGRITY FAILURE: flat cache sha256 mismatch (expected %s..., got %s...). '
                  'Quarantined as %s; rebuilding from the source zip.' % (ent['flat_sha256'][:16], fsha[:16], bad),
                  flush=True)
            print('[fastdata] building (%s)' % key, flush=True)
            return build(zip_path)
        stream = torch.load(ent['flat'], map_location='cpu', weights_only=True)
        if stream.dtype != torch.int64 or int(stream.numel()) != ent['numel']:
            raise RuntimeError('[fastdata] flat cache dtype/numel mismatch - refusing to load')
        # 第二道门：对实际加载进内存的张量字节做哈希（与文件哈希相互独立）
        raw = raw_sha256(stream)
        if 'raw_sha256' in ent:
            if raw != ent['raw_sha256']:
                raise RuntimeError(
                    '[fastdata] INTEGRITY FAILURE: the loaded tensor bytes of %s do not match the recorded raw hash '
                    '(expected %s..., got %s...). Refusing to load. The file hash passed, so the read path itself '
                    'returned different data - treat this machine\'s storage/memory as untrustworthy until explained.'
                    % (ent['flat'], ent['raw_sha256'][:16], raw[:16]))
        else:
            ent['raw_sha256'] = raw          # 旧索引条目（本字段加入前建立的缓存）：首次成功加载时补记
            _save_index(idx)
        print('[fastdata] loaded flat cache in %.0fs (sha256 %.0fs, file + loaded-tensor hashes verified): %s (%d tokens)' % (
            time.time() - t0, th, ent['flat'], stream.numel()), flush=True)
        return stream
    print('[fastdata] no usable cache for %s -> building (one-time, about 14 min)' % key, flush=True)
    return build(zip_path)
