# -*- coding: utf-8 -*-
"""s06_bench.py — 编解码速度 / 加载 / 内存 / 多进程扩展性。

项目
  1. 加载时间与常驻内存：legacy（311 MB JSON）vs OpenASHVoc2 各 profile
  2. 单进程编码吞吐（留出集 zh_ufw / en_ufw / zh_sft / code_repo）：chars/s、tokens/s
  3. 解码吞吐（ids/s）
  4. OpenASHVoc2 的耗时拆分：rjieba 切分 / 短语回并 / id 映射
  5. 多进程扩展性：Pool(1/4/8/16) 在 zh_ufw 留出集上的总吞吐
用法：  .venv\\Scripts\\python.exe scripts\\s06_bench.py [--artifact u16] [--workers 16]
"""
import argparse
import ctypes
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402
from openashvoc2.segment import Segmenter  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class _PMC(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong), ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]


def rss_mb():
    """当前进程常驻工作集（MB）。句柄按指针宽度传递，否则在 64 位下调用会静默失败。"""
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / 2 ** 20 if ok else float('nan')


_V = None


def _init(path):
    global _V
    _V = OpenASHVoc2(path)


def _enc(texts):
    n = 0
    c = 0
    for t in texts:
        n += len(_V.encode(t))
        c += len(t)
    return n, c


def _warm(_):
    _V.encode('预热' * 50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact', default='u16')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--skip-legacy', action='store_true')
    a = ap.parse_args()
    res = {}
    sets = {s: C.read_docs(C.eval_path(s)) for s in ('zh_ufw', 'en_ufw', 'zh_sft', 'code_repo')}
    zh = sets['zh_ufw']

    # 1. 加载
    print('== 1. 加载时间 / 常驻内存 ==', flush=True)
    m0 = rss_mb()
    path = os.path.join(C.ARTIFACTS, a.artifact)
    t0 = time.time()
    v = OpenASHVoc2(path)
    res['load_voc2'] = {'artifact': a.artifact, 'seconds': time.time() - t0, 'rss_delta_mb': rss_mb() - m0, 'rss_total_mb': rss_mb(),
                        'vocab_size': v.vocab_size, 'hot_k': v.hot_k, 'merges': v.n_merges}
    print('  OpenASHVoc2[%s]: %.2fs, 内存 +%.0f MB (V=%d, hot_k=%d, merges=%d)' % (
        a.artifact, res['load_voc2']['seconds'], res['load_voc2']['rss_delta_mb'], v.vocab_size, v.hot_k, v.n_merges), flush=True)
    ids_zh = None
    if not a.skip_legacy:
        sys.path.insert(0, C.REPO)
        from open_ash_voc import OpenASHVoc
        m0 = rss_mb()
        t0 = time.time()
        lv = OpenASHVoc(agent_voc_path=C.LEGACY_AGENT)
        lv.encode('预热')
        res['load_legacy'] = {'seconds': time.time() - t0, 'rss_delta_mb': rss_mb() - m0, 'rss_total_mb': rss_mb()}
        print('  legacy OpenASHVoc : %.2fs, 内存 +%.0f MB' % (res['load_legacy']['seconds'], res['load_legacy']['rss_delta_mb']), flush=True)

        # 2. 单进程编码：legacy
        print('\n== 2. 单进程编码吞吐 ==', flush=True)
        res['encode_legacy'] = {}
        for s, docs in sets.items():
            t0 = time.time()
            n = sum(len(lv.encode(d)) for d in docs)
            dt = time.time() - t0
            ch = sum(len(d) for d in docs)
            res['encode_legacy'][s] = {'Mchars_per_s': ch / dt / 1e6, 'Mtokens_per_s': n / dt / 1e6, 'chars_per_token': ch / n}
            print('  legacy   %-10s %.2f M字/s  %.2f M token/s' % (s, ch / dt / 1e6, n / dt / 1e6), flush=True)
        t0 = time.time()
        lid = [lv.encode(d) for d in zh]
        lt = time.time() - t0
        lout = [lv.decode(x) for x in lid[:500]]
        dt = time.time() - t0 - lt
        nl = sum(len(x) for x in lid[:500])
        res['decode_legacy'] = {'Mids_per_s': nl / max(1e-9, dt) / 1e6}
        print('  legacy decode: %.2f M id/s（无损 %d/%d）' % (nl / max(1e-9, dt) / 1e6, sum(o == d for o, d in zip(lout, zh[:500])), 500), flush=True)
        del lv

    res['encode_voc2'] = {}
    for s, docs in sets.items():
        v.encode(docs[0][:1000])
        t0 = time.time()
        n = 0
        for d in docs:
            n += len(v.encode(d))
        dt = time.time() - t0
        ch = sum(len(d) for d in docs)
        t0 = time.time()
        for d in docs[:max(1, len(docs) // 4)]:          # 再跑四分之一（缓存已热），作为"重复编码"速度
            v.encode(d)
        dt_w = time.time() - t0
        ch_w = sum(len(d) for d in docs[:max(1, len(docs) // 4)])
        res['encode_voc2'][s] = {'Mchars_per_s': ch / dt / 1e6, 'Mtokens_per_s': n / dt / 1e6, 'chars_per_token': ch / n,
                                 'Mchars_per_s_warm': ch_w / dt_w / 1e6}
        print('  voc2     %-10s %.2f M字/s  %.2f M token/s  （缓存热了以后 %.2f M字/s）' % (
            s, ch / dt / 1e6, n / dt / 1e6, ch_w / dt_w / 1e6), flush=True)
    t0 = time.time()
    ids_zh = [v.encode(d) for d in zh]
    print('  (voc2 zh_ufw 编码 %.2fs)' % (time.time() - t0), flush=True)

    # 3. 解码
    print('\n== 3. 解码吞吐 ==', flush=True)
    flat = [i for ids in ids_zh for i in ids]
    t0 = time.time()
    out = [v.decode(ids) for ids in ids_zh]
    dt = time.time() - t0
    assert all(o == d for o, d in zip(out, zh))
    res['decode_voc2'] = {'Mids_per_s': len(flat) / dt / 1e6}
    print('  voc2 decode: %.2f M id/s（%d ids，全部无损）' % (len(flat) / dt / 1e6, len(flat)), flush=True)

    # 4. 耗时拆分
    print('\n== 4. OpenASHVoc2 耗时拆分（zh_ufw，单进程）==', flush=True)
    rj = v.seg._engine()
    t0 = time.time()
    raw = [rj.cut(d, True) for d in zh]
    t_raw = time.time() - t0
    seg0 = Segmenter((), hmm=True)
    t0 = time.time()
    for d in zh:
        seg0.cut(d)
    t_seg0 = time.time() - t0
    t0 = time.time()
    for d in zh:
        v.seg.cut(d)
    t_seg = time.time() - t0
    t0 = time.time()
    for d in zh:
        v.encode(d)
    t_enc = time.time() - t0
    ch = sum(len(d) for d in zh)
    res['breakdown_voc2'] = {'rjieba_cut_s': t_raw, 'segment_nomerge_s': t_seg0, 'segment_merge_s': t_seg, 'encode_s': t_enc,
                             'chars': ch, 'Mchars_per_s_cut_only': ch / t_raw / 1e6, 'Mchars_per_s_encode': ch / t_enc / 1e6}
    print('  rjieba 切分 %.2fs (%.2f M字/s) | 无回并切分 %.2fs |带回并切分 %.2fs | 完整编码 %.2fs (%.2f M字/s)' % (
        t_raw, ch / t_raw / 1e6, t_seg0, t_seg, t_enc, ch / t_enc / 1e6), flush=True)

    # 4b. 热区大小的影响（冷区查找次数 / 编码速度）
    print('\n== 4b. 热区 hot_k 的影响（冷区查找次数与编码速度）==', flush=True)
    res['hot_k'] = {}
    for hk in (400000, 800000, 1200000):
        vk = OpenASHVoc2(path, hot_k=hk)
        r = {}
        for s in ('zh_ufw', 'en_ufw', 'code_repo', 'zh_sft'):
            vk.n_cold = 0
            vk.encode(sets[s][0][:500])
            vk.n_cold = 0
            t0 = time.time()
            n = sum(len(vk.encode(d)) for d in sets[s])
            dt = time.time() - t0
            ch = sum(len(d) for d in sets[s])
            r[s] = {'Mchars_per_s': ch / dt / 1e6, 'cold_per_Mtok': vk.n_cold / n * 1e6}
            print('  hot_k %7d  %-10s %.2f M字/s  冷区查找 %.0f / 百万 token' % (hk, s, ch / dt / 1e6, vk.n_cold / n * 1e6), flush=True)
        res['hot_k'][hk] = r
        del vk

    # 5. 多进程扩展性（计时不含 worker 启动与加载产物）
    chz = sum(len(d) for d in zh)
    print('\n== 5. 多进程扩展性（zh_ufw 留出集 %d 文档 / %.1f M 字）==' % (len(zh), chz / 1e6), flush=True)
    res['multiproc'] = {}
    # 5b. 线程扩展性：Rust 单趟编码器的热循环不持有 GIL，一个进程、一份词表就能并行（多进程模式每个 worker 各占一份词表）
    if getattr(v, '_rs', None) is not None:
        from concurrent.futures import ThreadPoolExecutor

        def enc_shared(docs):
            return sum(len(v.encode(d)) for d in docs)
        print('== 5b. 线程扩展性（Rust 单趟编码器，单进程、一份词表；先预热再计时）==', flush=True)
        res['threads'] = {}
        for w in (2, 4, 8, a.workers):
            size = max(1, (len(zh) + w - 1) // w)
            batches = [zh[i:i + size] for i in range(0, len(zh), size)]
            with ThreadPoolExecutor(w) as ex:
                list(ex.map(enc_shared, batches))        # 预热
                t1 = time.time()
                ns = list(ex.map(enc_shared, batches))
                dt = time.time() - t1
            n = sum(ns)
            res['threads'][w] = {'seconds': dt, 'Mchars_per_s': chz / dt / 1e6, 'Mtokens_per_s': n / dt / 1e6}
            print('  %2d 线程: encode %.2fs | %.2f M字/s | %.2f M token/s' % (w, dt, chz / dt / 1e6, n / dt / 1e6), flush=True)
    del v
    for w in (1, 4, 8, a.workers):
        batches = [zh[i:i + 50] for i in range(0, len(zh), 50)]
        t0 = time.time()
        with Pool(w, initializer=_init, initargs=(path,)) as pool:
            pool.map(_warm, range(w * 4))            # 每个 worker 都加载好产物并预热 rjieba
            pool.map(_enc, batches[:w * 3])          # 再预热几批（首次冷区 / 子词查找不摊进计时）
            t1 = time.time()
            tot = pool.map(_enc, batches)
            dt = time.time() - t1
        n = sum(x[0] for x in tot)
        res['multiproc'][w] = {'seconds': dt, 'startup_s': t1 - t0, 'Mchars_per_s': chz / dt / 1e6, 'Mtokens_per_s': n / dt / 1e6}
        print('  workers %2d: 启动 %.1fs | 编码 %.1fs  %.2f M字/s  %.2f M token/s' % (
            w, t1 - t0, dt, chz / dt / 1e6, n / dt / 1e6), flush=True)
    json.dump(res, open(os.path.join(C.RESULTS, 'bench_%s.json' % a.artifact), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved results/bench_%s.json' % a.artifact)


if __name__ == '__main__':
    main()
