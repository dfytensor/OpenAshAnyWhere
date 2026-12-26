# -*- coding: utf-8 -*-
"""test_spm_host.py — spm_host 两种后端与 spm.GpuSparseTable 的等价性测试（纯 CPU，不需要 GPU；GPU 路径在 DS20 与 DA20 之间另测）。
用法：python test_spm_host.py
检查项：
  1. 三种表的 V 初值逐位相同（同一种子）；
  2. 30 步「取行 → 加权求和 → 反向 → step」之后，每一步的 V / m / v / row_step 与 GpuSparseTable 对比（bf16 与 fp32 矩各一遍）；
  3. 快照与恢复（三个文件：活文件 + 两个快照槽）：snapshot 得到独立副本，活文件继续变化不影响它；load_state 把副本恢复成新的
     活文件（与快照时刻逐位相同），恢复后的表继续训练时快照逐字节不变；第二次存档写到另一个槽；快照被改动时恢复被拒绝；
  4. 文件表重新打开后内容不变；
  5. 导出的 bf16 裸文件逐字节相同；
  6. 行布局：dv=512、bf16 矩时每行正好 4096 字节（一个被命中的行 = 一次页读取）。
"""
import hashlib
import json
import os
import sys
import tempfile

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spm import GpuSparseTable          # noqa: E402
from spm_host import FileBackedTable, HostMomentTable   # noqa: E402

R, DV, STEPS, N_IDX = 4096, 512, 30, 5000
ok_all = True


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check(name, cond, detail=''):
    global ok_all
    ok_all &= bool(cond)
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail))


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


def make_all(state_dtype, path):
    ref = GpuSparseTable(R, DV, device='cpu', seed=7, state_dtype=state_dtype)
    hm = HostMomentTable(R, DV, device='cpu', seed=7, state_dtype=state_dtype)
    fa = FileBackedTable(R, DV, path=None, device='cpu', seed=7, state_dtype=state_dtype)
    ff = FileBackedTable(R, DV, path=path, device='cpu', seed=7, state_dtype=state_dtype, overwrite=True)
    return {'gpu': ref, 'host_moments': hm, 'file_anon': fa, 'file': ff}


def one_step(tables, idx, w, lr):
    """与 ProductKeyMemory.forward 相同的用法：gather → 加权求和 → 反向 → step。返回各表的前向输出。"""
    outs = {}
    for k, t in tables.items():
        val = t.gather(idx)
        (val * w).sum().backward()
        outs[k] = val.detach().clone()
        t.step(lr)
    return outs


def compare(tables, state_dtype, label):
    ref = tables['gpu']
    for k in ('host_moments', 'file_anon', 'file'):
        t = tables[k]
        dv_, dm, dd, ds = maxdiff(t.V, ref.V), maxdiff(t.m.float(), ref.m.float()), maxdiff(t.v.float(), ref.v.float()), int((t.row_step != ref.row_step).sum())
        scale = float(ref.V.abs().max()) + 1e-12
        same = (dv_ <= 1e-6 * scale) and dm == 0.0 and dd == 0.0 and ds == 0
        check('%s vs GpuSparseTable [%s]: V diff %.3g (rel %.2g) | m diff %g | v diff %g | row_step mismatches %d' % (
            label, k, dv_, dv_ / scale, dm, dd, ds), same)


def main():
    tmp = tempfile.mkdtemp(prefix='spm_host_', dir='/var/tmp' if os.path.isdir('/var/tmp') else None)
    path = os.path.join(tmp, 'L3.tbl')
    for state_dtype in ('bf16', 'fp32'):
        print('=== state_dtype = %s ===' % state_dtype)
        tables = make_all(state_dtype, path)
        ref = tables['gpu']
        for k in ('host_moments', 'file_anon', 'file'):
            check('initial V identical to GpuSparseTable [%s]' % k, torch.equal(tables[k].V, ref.V))
        check('row layout: 4096 bytes per row (dv=512, %s moments)' % state_dtype,
              tables['file'].row_bytes == (4096 if state_dtype == 'bf16' else 8192), 'row_bytes=%d' % tables['file'].row_bytes)
        g = torch.Generator().manual_seed(123)
        worst = 0.0
        for s in range(STEPS):
            idx = torch.randint(0, R, (N_IDX,), generator=g)           # 大量重复行，考察唯一行合并与逐行步数
            w = torch.randn(N_IDX, DV, generator=g)
            outs = one_step(tables, idx, w, lr=1e-3 * (0.5 + s % 3))
            for k in ('host_moments', 'file_anon', 'file'):
                worst = max(worst, maxdiff(outs[k], outs['gpu']))
        check('forward gather outputs match over %d steps' % STEPS, worst == 0.0, 'max diff %g' % worst)
        compare(tables, state_dtype, 'after %d steps' % STEPS)
        check('step with nothing pending returns 0', ref.step(1e-3) == 0 and tables['file'].step(1e-3) == 0)
        tf = tables['file']
        tf.gather(torch.arange(8)).sum().backward()
        tf.zero_grad()
        check('zero_grad drops pending grads', tf.step(1e-3) == 0)

        # 5. export
        pe, pf = os.path.join(tmp, 'ref.bin'), os.path.join(tmp, 'file.bin')
        ref.export_ssd_bin(pe)
        tables['file'].export_ssd_bin(pf)
        hm0 = tables['host_moments']
        hm0.export_ssd_bin(os.path.join(tmp, 'hm.bin'))
        check('exported bf16 files are byte-identical (file table and host_moments table vs GpuSparseTable)',
              open(pe, 'rb').read() == open(pf, 'rb').read() == open(os.path.join(tmp, 'hm.bin'), 'rb').read())

        # 3. snapshot / adopt
        ff = tables['file']
        meta = ff.snapshot(os.path.join(tmp, 'snap_%s.tbl' % state_dtype))
        snap_V, snap_m, snap_v, snap_rs = ff.V.clone(), ff.m.clone(), ff.v.clone(), ff.row_step.clone()
        idx = torch.randint(0, R, (N_IDX,), generator=g)
        one_step({'file': ff}, idx, torch.randn(N_IDX, DV, generator=g), 1e-3)      # 活文件继续变
        check('live file changed after the snapshot', maxdiff(ff.V, snap_V) > 0)
        other = FileBackedTable(R, DV, path=os.path.join(tmp, 'other_%s.tbl' % state_dtype), device='cpu', seed=99,
                                state_dtype=state_dtype, overwrite=True)
        check('a different seed gives a different table', not torch.equal(other.V, snap_V))
        live = other.path
        other.load_state(meta)                                    # 与训练脚本的续训路径相同：load_extra_state -> table.load_state
        check('restore: V / m / v / row_step equal the snapshot-time state',
              torch.equal(other.V, snap_V) and torch.equal(other.m, snap_m) and torch.equal(other.v, snap_v) and torch.equal(other.row_step, snap_rs))
        check('restore: training continues in the live file, not in the snapshot', other.path == live and other.path != meta['file'])
        one_step({'other': other}, torch.randint(0, R, (N_IDX,), generator=g), torch.randn(N_IDX, DV, generator=g), 1e-3)
        check('restore: the snapshot file is byte-identical after the restored table kept training', sha256_of(meta['file']) == meta['sha256'])
        meta2 = other.snapshot(os.path.join(tmp, 'snap2_%s.tbl' % state_dtype))       # 第二次存档：另一个槽
        snap2_V = other.V.clone()
        check('second snapshot: another slot, hash matches the file', meta2['file'] != meta['file'] and sha256_of(meta2['file']) == meta2['sha256'])
        one_step({'other': other}, torch.randint(0, R, (N_IDX,), generator=g), torch.randn(N_IDX, DV, generator=g), 1e-3)
        other.load_state(meta2)
        check('restore twice: equals the second snapshot', torch.equal(other.V, snap2_V))
        check('both snapshots still intact', sha256_of(meta['file']) == meta['sha256'] and sha256_of(meta2['file']) == meta2['sha256'])
        try:
            json.dumps(meta2)
            check('snapshot metadata is JSON-serializable (no tensors): ' + ', '.join(sorted(meta2)), True)
        except TypeError as e:
            check('snapshot metadata is JSON-serializable (no tensors)', False, str(e))
        third = FileBackedTable(R, DV, path=os.path.join(tmp, 'third_%s.tbl' % state_dtype), device='cpu', seed=5,
                                state_dtype=state_dtype, overwrite=True)
        with open(meta2['row_step_file'], 'r+b') as f:                                 # 损坏逐步步数的附带文件
            f.seek(0)
            f.write(b'\x07' * 8)
        try:
            third.load_state(meta2)
            check('restore refuses a corrupted row_step side file', False)
        except AssertionError as e:
            check('restore refuses a corrupted row_step side file', 'row_step' in str(e), str(e)[:60])
        with open(meta['file'], 'r+b') as f:                                           # 损坏第一份快照
            f.seek(0, 2)
            f.seek(f.tell() - 4096)
            f.write(b'\x01' * 16)
        try:
            third.load_state(meta)
            check('restore refuses a corrupted snapshot', False)
        except AssertionError as e:
            check('restore refuses a corrupted snapshot', 'sha256' in str(e), str(e)[:60])

        # 3b. host mode: anonymous host-memory live table + on-disk snapshots (the mode meant for real runs)
        host = FileBackedTable(R, DV, path=None, device='cpu', seed=21, state_dtype=state_dtype)
        check('host mode: anonymous table, persists through snapshots', host.path is None and host.persist == 'snapshot')
        try:
            host.state()
            check('host mode: state() is refused (snapshots only)', False)
        except AssertionError:
            check('host mode: state() is refused (snapshots only)', True)
        one_step({'h': host}, torch.randint(0, R, (N_IDX,), generator=g), torch.randn(N_IDX, DV, generator=g), 1e-3)
        mh = host.snapshot(os.path.join(tmp, 'host_%s.tbl' % state_dtype))
        hV, hm_, hv_, hrs = host.V.clone(), host.m.clone(), host.v.clone(), host.row_step.clone()
        one_step({'h': host}, torch.randint(0, R, (N_IDX,), generator=g), torch.randn(N_IDX, DV, generator=g), 1e-3)
        check('host mode: live table moved on after the snapshot', maxdiff(host.V, hV) > 0)
        h2 = FileBackedTable(R, DV, path=None, device='cpu', seed=99, state_dtype=state_dtype)
        h2.load_state(mh)
        check('host mode: restored table equals the snapshot-time state (V / m / v / row_step)',
              torch.equal(h2.V, hV) and torch.equal(h2.m, hm_) and torch.equal(h2.v, hv_) and torch.equal(h2.row_step, hrs))
        check('host mode: snapshot file intact after restore', sha256_of(mh['file']) == mh['sha256'])

        # 4. reopen
        hm = tables['host_moments']
        st = hm.state()
        hm2 = HostMomentTable(R, DV, device='cpu', seed=99, state_dtype=state_dtype)
        hm2.load_state(st)
        check('HostMomentTable state()/load_state() round-trip', torch.equal(hm2.V, ref.V) and torch.equal(hm2.m, ref.m) and torch.equal(hm2.row_step, ref.row_step))
        again = FileBackedTable(R, DV, path=path, device='cpu', seed=99, state_dtype=state_dtype)   # 尺寸相符 → 不重新初始化
        check('FileBackedTable reopened on the same path keeps its content', torch.equal(again.V, ff.V) and torch.equal(again.m, ff.m))
    print('\nALL PASS' if ok_all else '\nSOME TESTS FAILED')
    for fn in os.listdir(tmp):
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
