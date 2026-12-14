# -*- coding: utf-8 -*-
"""ufw_data.py — Ultra-FineWeb-zh token 语料（tokenize_corpus.py 的输出：每个分片一个 uint16 数组）的训练侧读取器。

窗口划分：每个分片内部按 (L+1) 不重叠地切窗（分片末尾不足一个窗口的余数丢弃，窗口不跨分片），
所以同一 epoch 里每个 token 恰好出现在一个训练窗口里一次。
内存：uint16 原样常驻（6B token ≈ 12 GB）；取批时才转成 int64 张量。"""
import hashlib
import json
import os

import numpy as np
import torch


def sha256_file(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class UFWCorpus:
    def __init__(self, token_dir, parts, seq_len, in_ram=True, verify=True):
        """verify=True：按 manifest.json 里登记的 u16_sha256 逐文件校验 token 文件（本机的磁盘出过 mtime 不变的比特翻转；
        语料只在启动时读一次，坏了不会自己报错）。没有登记哈希的文件直接拒绝加载。"""
        self.L = int(seq_len)
        man_path = os.path.join(token_dir, 'manifest.json')
        man = json.load(open(man_path, encoding='utf-8')) if os.path.exists(man_path) else {}
        self.arrays, self.n_win = [], []
        for p in parts:
            key = 'part-%03d' % p
            path = os.path.join(token_dir, key + '.u16.npy')
            if verify:
                want = (man.get(key) or {}).get('u16_sha256')
                if not want:
                    raise RuntimeError('%s has no recorded sha256 in manifest.json - refusing to load unverified data' % key)
                got = sha256_file(path)
                if got != want:
                    raise RuntimeError('%s sha256 mismatch (expected %s, got %s) - refusing to load' % (key, want[:16], got[:16]))
            a = np.load(path) if in_ram else np.load(path, mmap_mode='r')
            self.arrays.append(a)
            self.n_win.append(a.size // (self.L + 1))
        self.n_win = np.asarray(self.n_win, dtype=np.int64)
        self.win_start = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(self.n_win)])
        self.total_tokens = int(sum(a.size for a in self.arrays))
        self.total_windows = int(self.win_start[-1])
        self._ar = np.arange(self.L + 1, dtype=np.int64)

    def part_of(self, widx):
        return np.searchsorted(self.win_start, widx, side='right') - 1

    def gather(self, widx):
        """widx: 全局窗口号数组 -> torch.int64 (len(widx), L+1)"""
        widx = np.asarray(widx, dtype=np.int64)
        out = np.empty((widx.size, self.L + 1), dtype=np.int64)
        part = self.part_of(widx)
        for p in np.unique(part):
            m = part == p
            local = (widx[m] - self.win_start[p]) * (self.L + 1)
            out[m] = self.arrays[p][local[:, None] + self._ar[None, :]]
        return torch.from_numpy(out)

    def val_windows(self, part, n_win, seq_len=None):
        """在某个分片里等间隔取 n_win 个窗口号（长度可为 1024 / 2048：在该分片内按 seq_len+1 重新切窗）"""
        sl = int(seq_len or self.L)
        a = self.arrays[part]
        n_av = a.size // (sl + 1)
        k = min(int(n_win), n_av)
        stride = max(1, n_av // k)
        local = (np.arange(k, dtype=np.int64) * stride) * (sl + 1)
        blk = a[local[:, None] + np.arange(sl + 1, dtype=np.int64)[None, :]]
        return torch.from_numpy(blk.astype(np.int64))
