# -*- coding: utf-8 -*-
"""spm_host.py — 把稀疏值表及其 Adam 状态搬出显存。接口与 spm.GpuSparseTable 相同（V / gather / zero_grad / step / state /
load_state / num_params / device / to），可以直接替换 ProductKeyMemory.table。前向取行、反向暂存梯度的约定也与
spm._SparseGather 相同。

两种后端：
  HostMomentTable  值表 V 仍在 device（fp32），一阶 / 二阶矩放在主机锁页内存。矩用 bf16 时每个值参数占显存 4 字节而不是
                   8 字节，同一张卡能训的表翻倍。步末只把被命中行的矩搬上 device 做 Adam，再写回主机。
  FileBackedTable  V 与矩全部放在一个内存映射文件里（可放 NVMe；path=None 时用匿名主机内存），按行交错存放
                   [V (fp32) | m | v]，行末补齐到 4 KB：一个被命中的行 = 一次页读取。每步只把被命中的行搬上 device，
                   做与 GpuSparseTable.step 相同的逐行 Adam，再写回文件。表的大小只受硬盘 / 主机内存限制。
                   附带快照：snapshot() 把当前表写成一个带哈希的独立文件，adopt() 核对哈希后改用它——续训档与表文件因此
                   可以严格对齐到同一步（见文末「快照与续训」）。

数值：Adam 的全部算术都在 device 上、按 GpuSparseTable.step 的同一顺序进行；两个后端与 GpuSparseTable 的差别只在数据
存放的位置与搬运方式。device='cpu' 时两个后端都退化成纯 CPU 路径（测试用）。

快照与续训（FileBackedTable，两种放法共用；每个表在盘上是「活文件（仅 'file' 放法）+ 两个轮换的快照槽」）：
  存续训档时：对每个表调用 snapshot(空闲的快照槽)，得到此刻的独立副本 + SHA-256；把返回的元数据（而不是数据）放进续训档。
  正被上一份续训档引用的槽不动，所以任何时刻续训档引用的文件都不会被改写；活表照常继续被训练改写。
  崩溃后续训：调用 restore_from(元数据)：核对哈希，把快照恢复成新的活表（'host' 读进内存；'file' 复制成新的活文件），再继续训练。
  快照本身不变，于是又一次在下次存档前崩溃也仍然安全。
  代价：每次存档一次整表写盘，每次恢复一次整表读盘；'file' 放法另需 3 倍表大小的磁盘。
"""
import hashlib
import os

import numpy as np
import torch

PAGE = 4096


def _cpu(t):
    """始终返回 CPU 上的副本（Tensor.cpu() 对已在 CPU 的张量返回自身，会让状态字典跟着活表继续变）。"""
    return t.detach().to('cpu', copy=True)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _export_bf16_rows(V, num_rows, path):
    """推理用的 bf16 裸文件（每行 dv × 2 字节），分块写出；与 GpuSparseTable.export_ssd_bin 的格式相同。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        for s in range(0, num_rows, 65536):
            f.write(V[s:s + 65536].to('cpu', dtype=torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class _HostGather(torch.autograd.Function):
    """与 spm._SparseGather 相同的约定：前向取 V 行；反向把 (idx, grad_out) 暂存给 table.step（步末统一处理）。"""

    @staticmethod
    def forward(ctx, _anchor, table, idx):
        ctx.table = table
        ctx.idx = idx
        return table._gather_rows(idx)

    @staticmethod
    def backward(ctx, grad_out):
        ctx.table._pending.append((ctx.idx, grad_out))
        return None, None, None


def _accumulate(idx, g_all, num_rows_dim, device):
    """与 GpuSparseTable.step 的前半段逐行相同：合并重复行、逐行范数裁剪。返回 (唯一行号 u, 累积并裁剪后的梯度 g)。"""
    u, inv = torch.unique(idx, return_inverse=True)
    g = torch.zeros(u.numel(), num_rows_dim, device=device, dtype=torch.float32)
    g.index_add_(0, inv, g_all)
    return u, g


def _adam_rows(mr, vr, g, t, lr, beta1, beta2, eps):
    """对已取到 device 上的 Adam 矩行做与 GpuSparseTable.step 相同的递推（偏差校正用逐行步数 t）。
    返回 (m, v, upd)：m / v 是 fp32 结果，upd 是要从 V 行里减掉的量（lr × 步长），由调用方写回自己的 V。"""
    m = mr.float().mul_(beta1).add_(g, alpha=1.0 - beta1)
    v = vr.float().mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
    upd = (m / (1.0 - beta1 ** t)) / ((v / (1.0 - beta2 ** t)).sqrt_().add_(eps))
    return m, v, upd


class HostMomentTable:
    """V 在 device，Adam 矩在主机（device 为 cuda 时用锁页内存 + 异步拷贝）。"""

    def __init__(self, num_rows, row_dim, init_std=0.02, device='cuda', seed=2024, state_dtype='bf16'):
        g = torch.Generator(device='cpu').manual_seed(seed)
        self.state_dtype = torch.bfloat16 if str(state_dtype) == 'bf16' else torch.float32
        self.dev = torch.device(device)
        self.V = (torch.randn(num_rows, row_dim, generator=g) * init_std).to(self.dev)
        self.m = torch.zeros(num_rows, row_dim, dtype=self.state_dtype)
        self.v = torch.zeros(num_rows, row_dim, dtype=self.state_dtype)
        if self.dev.type == 'cuda':
            self.m, self.v = self.m.pin_memory(), self.v.pin_memory()
        self.row_step = torch.zeros(num_rows, dtype=torch.int32, device=self.dev)
        self._pending = []
        self._anchor = torch.zeros(1, device=self.dev, requires_grad=True)
        self._pin = {}

    @property
    def num_params(self):
        return self.V.numel()

    @property
    def device(self):
        return self.V.device

    def to(self, device):
        dev = torch.device(device)
        if self.V.device != dev:
            self.V = self.V.to(dev)
            self.row_step = self.row_step.to(dev)
            self._anchor = torch.zeros(1, device=dev, requires_grad=True)
            self._pending = []
            self._pin = {}
            if dev.type == 'cuda' and not self.m.is_pinned():
                self.m, self.v = self.m.pin_memory(), self.v.pin_memory()
        return self

    def _gather_rows(self, idx):
        return self.V.index_select(0, idx)

    def gather(self, idx):
        return _HostGather.apply(self._anchor, self, idx.reshape(-1))

    def zero_grad(self):
        self._pending = []

    def _pinned(self, key, shape, dtype):
        """复用的锁页缓冲区（按需增长）。"""
        need = 1
        while need < shape[0]:
            need *= 2
        buf = self._pin.get(key)
        if buf is None or buf.shape[0] < shape[0]:
            buf = torch.empty((need,) + tuple(shape[1:]), dtype=dtype, pin_memory=True)
            self._pin[key] = buf
        return buf[:shape[0]]

    @torch.no_grad()
    def step(self, lr, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip=1.0):
        if not self._pending:
            return 0
        idx = torch.cat([i for i, _ in self._pending])
        g_all = torch.cat([g for _, g in self._pending], dim=0).float()
        self._pending = []
        u, g = _accumulate(idx, g_all, self.V.shape[1], self.dev)
        if grad_clip:
            n_ = g.norm(dim=1, keepdim=True)
            g = torch.where(n_ > grad_clip, g * (grad_clip / n_.clamp(min=1e-12)), g)
        if self.dev.type == 'cuda':
            u_h = u.to('cpu')                                   # 同步点：此刻梯度已经算完
            U = int(u_h.numel())
            sm, sv = self._pinned('m', (U, self.V.shape[1]), self.state_dtype), self._pinned('v', (U, self.V.shape[1]), self.state_dtype)
            torch.index_select(self.m, 0, u_h, out=sm)
            torch.index_select(self.v, 0, u_h, out=sv)
            mr, vr = sm.to(self.dev, non_blocking=True).float(), sv.to(self.dev, non_blocking=True).float()
        else:
            u_h, U = u, int(u.numel())
            mr, vr = self.m.index_select(0, u).float(), self.v.index_select(0, u).float()
        t = (self.row_step.index_select(0, u) + 1).float().unsqueeze(1)
        m, v, upd = _adam_rows(mr, vr, g, t, lr, beta1, beta2, eps)
        self.V.index_add_(0, u, upd, alpha=-lr)                # 与 GpuSparseTable.step 是同一个算子
        m, v = m.to(self.state_dtype), v.to(self.state_dtype)
        if self.dev.type == 'cuda':
            om, ov = self._pinned('om', (U, self.V.shape[1]), self.state_dtype), self._pinned('ov', (U, self.V.shape[1]), self.state_dtype)
            om.copy_(m, non_blocking=True)
            ov.copy_(v, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            self.m.index_copy_(0, u_h, om)
            self.v.index_copy_(0, u_h, ov)
        else:
            self.m.index_copy_(0, u_h, m)
            self.v.index_copy_(0, u_h, v)
        self.row_step.index_add_(0, u, torch.ones_like(u, dtype=torch.int32))
        return U

    def state(self):
        return {'V': _cpu(self.V), 'm': _cpu(self.m), 'v': _cpu(self.v), 'row_step': _cpu(self.row_step)}

    def load_state(self, st):
        with torch.no_grad():
            self.V.copy_(st['V'].to(device=self.V.device, dtype=self.V.dtype))
            self.m.copy_(st['m'].to(dtype=self.m.dtype))
            self.v.copy_(st['v'].to(dtype=self.v.dtype))
            self.row_step.copy_(st['row_step'].to(device=self.V.device, dtype=self.row_step.dtype))

    def export_ssd_bin(self, path):
        _export_bf16_rows(self.V, self.V.shape[0], path)


class FileBackedTable:
    """V + Adam 矩全部在一个按行交错的缓冲区里，每步只搬运被命中的行。缓冲区两种放法：
      path=None（后端 'host'）：匿名主机内存，不会被换出，训练期最安全；只靠 snapshot() 落盘。
      path=文件（后端 'file'）：内存映射文件；整体留在页缓存里时与匿名内存同速，一旦内存吃紧、页被换出，每次缺页就是一次
      冷随机读（本机实测 6k–16k IOPS），所以只适合表远小于可用内存的场合。
    两种放法的持久化都只走 snapshot() / restore_from()（见模块说明）。
    """
    persist = 'snapshot'                                      # GDNPKMWrapper 据此决定续训档里放快照元数据而不是张量

    def __init__(self, num_rows, row_dim, path=None, init_std=0.02, device='cuda', seed=2024, state_dtype='bf16', overwrite=False):
        self.num_rows, self.dv = int(num_rows), int(row_dim)
        self.state_dtype = torch.bfloat16 if str(state_dtype) == 'bf16' else torch.float32
        self.init_std, self.seed, self.path = float(init_std), int(seed), path
        ms = torch.empty((), dtype=self.state_dtype).element_size()
        self.lay = (0, self.dv * 4, self.dv * 4, self.dv * ms)       # (V 起点, V 字节数, m 起点, 单个矩的字节数)；v 紧跟在 m 之后
        body = self.dv * 4 + 2 * self.dv * ms
        self.row_bytes = ((body + PAGE - 1) // PAGE) * PAGE
        nbytes = self.num_rows * self.row_bytes
        fresh, preexisting = True, False
        if path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            if os.path.exists(path):
                if not overwrite:
                    assert os.path.getsize(path) == nbytes, 'existing table file %s has %d bytes, expected %d' % (
                        path, os.path.getsize(path), nbytes)
                    fresh = False                       # 尺寸相符：当作已有的表（由 adopt / load_state 核对内容）
                else:
                    preexisting = True
                    if os.path.getsize(path) != nbytes:
                        os.remove(path)
                        preexisting = False
            self.buf = torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8)
        else:
            self.buf = torch.zeros(nbytes, dtype=torch.uint8)
        self.dev = torch.device(device)
        self.row_step = torch.zeros(self.num_rows, dtype=torch.int32, device=self.dev)
        self._pending = []
        self._anchor = torch.zeros(1, device=self.dev, requires_grad=True)
        self._pin = {}
        self._bind()
        if fresh:
            self._init_values(preexisting)                  # 新建的文件是稀疏零文件；覆盖旧文件时要把矩显式清零

    def _view(self, rows, off, nbytes, dtype):
        return rows[:, off:off + nbytes].view(dtype)

    def _bind(self):
        self.rows = self.buf.view(self.num_rows, self.row_bytes)
        o_v, n_v, o_m, n_m = self.lay
        self.V = self._view(self.rows, o_v, n_v, torch.float32)
        self.m = self._view(self.rows, o_m, n_m, self.state_dtype)
        self.v = self._view(self.rows, o_m + n_m, n_m, self.state_dtype)

    def _init_values(self, preexisting=False):
        """V 的初值与 GpuSparseTable 相同（同一种子）。小表一次性生成（逐位相同）；超过 2^28 个值的表分块生成（随机流不同，仅此差别）。"""
        g = torch.Generator(device='cpu').manual_seed(self.seed)
        with torch.no_grad():
            step = max(1, (1 << 24) // self.dv)
            if self.num_rows * self.dv <= 1 << 28:
                self.V.copy_(torch.randn(self.num_rows, self.dv, generator=g) * self.init_std)
            else:
                for s in range(0, self.num_rows, step):
                    e = min(self.num_rows, s + step)
                    self.V[s:e].copy_(torch.randn(e - s, self.dv, generator=g) * self.init_std)
            if preexisting:                                  # 覆盖旧文件：矩必须是 0（新建的稀疏文件本来就是 0）
                for s in range(0, self.num_rows, max(1, step)):
                    e = min(self.num_rows, s + max(1, step))
                    self.m[s:e].zero_()
                    self.v[s:e].zero_()

    @property
    def num_params(self):
        return self.num_rows * self.dv

    @property
    def device(self):
        return self.dev

    def to(self, device):
        dev = torch.device(device)
        if self.dev != dev:
            self.row_step = self.row_step.to(dev)
            self._anchor = torch.zeros(1, device=dev, requires_grad=True)
            self._pending = []
            self._pin = {}
            self.dev = dev
        return self

    def _pinned(self, key, shape):
        need = 1
        while need < shape[0]:
            need *= 2
        buf = self._pin.get(key)
        if buf is None or buf.shape[0] < shape[0]:
            buf = torch.empty((need,) + tuple(shape[1:]), dtype=torch.uint8, pin_memory=True)
            self._pin[key] = buf
        return buf[:shape[0]]

    def _gather_rows(self, idx):
        idx = idx.reshape(-1)
        n = int(idx.numel())
        o_v, n_v, _, _ = self.lay
        if self.dev.type != 'cuda':
            return self.V.index_select(0, idx)
        idx_h = idx.to('cpu')                                   # 同步点
        st = self._pinned('gv', (n, n_v))
        torch.index_select(self.rows[:, o_v:o_v + n_v], 0, idx_h, out=st)
        return st.view(torch.float32).to(self.dev, non_blocking=True)

    def gather(self, idx):
        return _HostGather.apply(self._anchor, self, idx.reshape(-1))

    def zero_grad(self):
        self._pending = []

    @torch.no_grad()
    def step(self, lr, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip=1.0):
        if not self._pending:
            return 0
        idx = torch.cat([i for i, _ in self._pending])
        g_all = torch.cat([g for _, g in self._pending], dim=0).float()
        self._pending = []
        u, g = _accumulate(idx, g_all, self.dv, self.dev)
        if grad_clip:
            n_ = g.norm(dim=1, keepdim=True)
            g = torch.where(n_ > grad_clip, g * (grad_clip / n_.clamp(min=1e-12)), g)
        cuda = self.dev.type == 'cuda'
        u_h = u.to('cpu') if cuda else u
        U = int(u_h.numel())
        if cuda:
            st = self._pinned('sr', (U, self.row_bytes))
            torch.index_select(self.rows, 0, u_h, out=st)
            dr = st.to(self.dev, non_blocking=True)             # [U, row_bytes] uint8
        else:
            dr = torch.index_select(self.rows, 0, u_h)
        o_v, n_v, o_m, n_m = self.lay
        Vr, mr, vr = self._view(dr, o_v, n_v, torch.float32), self._view(dr, o_m, n_m, self.state_dtype), self._view(dr, o_m + n_m, n_m, self.state_dtype)
        t = (self.row_step.index_select(0, u) + 1).float().unsqueeze(1)
        m, v, upd = _adam_rows(mr, vr, g, t, lr, beta1, beta2, eps)
        Vr.add_(upd, alpha=-lr)                                # 行缓冲里就地更新，整行写回
        mr.copy_(m.to(self.state_dtype))
        vr.copy_(v.to(self.state_dtype))
        if cuda:
            so = self._pinned('sw', (U, self.row_bytes))
            so.copy_(dr, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            self.rows.index_copy_(0, u_h, so)
        else:
            self.rows.index_copy_(0, u_h, dr)
        self.row_step.index_add_(0, u, torch.ones_like(u, dtype=torch.int32))
        return U

    # ---- 持久化（三个文件：活文件 + 两个轮换的快照槽；见模块说明「快照与续训」）----
    @property
    def file_backed(self):
        return self.path is not None

    def _meta(self, file, sha):
        """快照元数据：全部是字符串和整数（可以直接写进 JSON）。逐行步数不在主文件里，存在 <快照>.rowstep，这里只放它的路径与哈希。"""
        rs = file + '.rowstep'
        return {'file_backed': True, 'file': file, 'sha256': sha, 'num_rows': self.num_rows, 'row_dim': self.dv,
                'row_bytes': self.row_bytes, 'state_dtype': 'bf16' if self.state_dtype == torch.bfloat16 else 'fp32',
                'row_step_file': rs, 'row_step_sha256': _sha256_file(rs)}

    def state(self):
        raise AssertionError('FileBackedTable persists only through snapshot() / restore_from() (see the module docstring)')

    def snapshot(self, dst):
        """把当前活表写成独立文件 dst（先写 .tmp、fsync、再原子改名），返回可放进续训档的元数据（含 SHA-256）。
        dst 必须是一个没有被任何续训档引用的快照槽；活文件照常被训练改写，dst 不受影响。"""
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        tmp = dst + '.tmp'
        h = hashlib.sha256()
        mv = self.buf.numpy()
        with open(tmp, 'wb') as f:
            for s in range(0, mv.nbytes, 1 << 26):
                b = mv[s:s + (1 << 26)].tobytes()
                f.write(b)
                h.update(b)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        torch.save(_cpu(self.row_step), tmp + '.rs')
        os.replace(tmp + '.rs', dst + '.rowstep')
        return self._meta(dst, h.hexdigest())

    def load_state(self, st):
        assert st.get('file_backed'), 'FileBackedTable restores only from a snapshot (restore_from)'
        return self.restore_from(st)

    def restore_from(self, meta, verify=True):
        """崩溃后续训：核对快照的哈希，把它恢复成新的活表，再从它继续训练。
        匿名表（path=None）：把快照读进主机内存（先读完并核对哈希，再一次性覆盖）。
        文件表：把快照复制成新的活文件（写 .tmp、fsync、原子改名后重新映射）。
        快照本身不被改动，所以即使又一次在下次存档前崩溃，续训档引用的那一份仍然完好。"""
        nbytes = self.num_rows * self.row_bytes
        assert int(meta['num_rows']) == self.num_rows and int(meta['row_dim']) == self.dv and int(meta['row_bytes']) == self.row_bytes, \
            'snapshot geometry differs from this table'
        assert os.path.getsize(meta['file']) == nbytes, 'snapshot file size mismatch'
        assert _sha256_file(meta['row_step_file']) == meta['row_step_sha256'], 'row_step side file sha256 mismatch'
        h = hashlib.sha256()
        if self.path is None:
            mv = self.buf.numpy()
            pos = 0
            with open(meta['file'], 'rb') as f:
                while True:
                    b = f.read(1 << 26)
                    if not b:
                        break
                    h.update(b)
                    mv[pos:pos + len(b)] = np.frombuffer(b, dtype=np.uint8)
                    pos += len(b)
            assert pos == nbytes, 'snapshot shorter than expected (%d of %d bytes)' % (pos, nbytes)
            assert (not verify) or h.hexdigest() == meta['sha256'], 'snapshot sha256 mismatch'
        else:
            tmp = self.path + '.tmp'
            with open(meta['file'], 'rb') as f, open(tmp, 'wb') as g:
                while True:
                    b = f.read(1 << 26)
                    if not b:
                        break
                    h.update(b)
                    g.write(b)
                g.flush()
                os.fsync(g.fileno())
            assert (not verify) or h.hexdigest() == meta['sha256'], 'snapshot sha256 mismatch'
            os.replace(tmp, self.path)                       # 旧映射随旧 storage 回收；新映射指向新的活文件
            self.buf = torch.from_file(self.path, shared=True, size=nbytes, dtype=torch.uint8)
            self._bind()
        with torch.no_grad():
            self.row_step.copy_(torch.load(meta['row_step_file'], map_location='cpu', weights_only=True).to(device=self.dev, dtype=torch.int32))
        self._pending = []
        return self

    def export_ssd_bin(self, path):
        _export_bf16_rows(self.V, self.num_rows, path)
