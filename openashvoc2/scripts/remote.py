# -*- coding: utf-8 -*-
"""remote.py — 只用 HTTP Range 请求远程读 parquet（经 hf-mirror），带块缓存；给 s09_public_bench.py 取每种语言开头 2 MiB 的文本用。"""
import io
import urllib.request

UA = {'User-Agent': 'Mozilla/5.0 (openashvoc2 research)'}


class HttpFile(io.RawIOBase):
    """按块缓存的只读远程文件；pyarrow 可以直接当随机访问文件用。"""

    def __init__(self, url, block=1 << 20, cache_blocks=64):
        self.url = url
        self.pos = 0
        self.block = block
        self.cache = {}                 # 块号 -> bytes
        self.order = []
        self.cache_blocks = cache_blocks
        self.bytes_fetched = 0
        self.requests = 0
        req = urllib.request.Request(url, headers=UA, method='HEAD')
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers['Content-Length'])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def _get_block(self, k):
        b = self.cache.get(k)
        if b is None:
            start = k * self.block
            end = min(self.size, start + self.block) - 1
            req = urllib.request.Request(self.url, headers=dict(UA, Range='bytes=%d-%d' % (start, end)))
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=180) as r:
                        b = r.read()
                    break
                except Exception:
                    if attempt == 3:
                        raise
            self.requests += 1
            self.bytes_fetched += len(b)
            self.cache[k] = b
            self.order.append(k)
            if len(self.order) > self.cache_blocks:
                self.cache.pop(self.order.pop(0), None)
        return b

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        out = []
        p = self.pos
        end = min(self.size, self.pos + n)
        while p < end:
            k = p // self.block
            b = self._get_block(k)
            off = p - k * self.block
            take = min(end - p, len(b) - off)
            out.append(b[off:off + take])
            p += take
        self.pos = end
        return b''.join(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)
