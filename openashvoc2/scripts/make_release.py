# -*- coding: utf-8 -*-
"""make_release.py — 打 Release 资产：词表产物压缩包（每个产物一个 zip，解压到 openashvoc2/ 目录即可用）、
预编译的 C / Rust 扩展、源码快照、SHA256SUMS（始终覆盖 dist/ 里全部 zip）。产物目录 dist/（不进库）。

用法：  .venv\\Scripts\\python.exe scripts\\make_release.py                       # 全部
       .venv\\Scripts\\python.exe scripts\\make_release.py --artifacts ""          # 只重打扩展和源码包
       .venv\\Scripts\\python.exe scripts\\make_release.py --artifacts v262144_xl --no-source --no-extensions
"""
import argparse
import hashlib
import os
import sys
import sysconfig
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, 'dist')
SKIP_DIRS = {'artifacts', '__pycache__', 'data', 'dist', 'build', 'target', '.git', '.pytest_cache', '.idea'}
SKIP_EXT = {'.pyc', '.pyd', '.so', '.pkl', '.npz', '.npy', '.bin', '.pt', '.o', '.obj', '.exp', '.lib', '.pdb', '.dll', '.exe'}
SKIP_NAMES = {'train.out.txt'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def skip_dir(name):
    return name in SKIP_DIRS or name.startswith('.venv')


def source_files():
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(x for x in dirs if not skip_dir(x))
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1].lower()
            if ext in SKIP_EXT or fn in SKIP_NAMES:
                continue
            p = os.path.join(d, fn)
            yield p, 'openashvoc2/' + os.path.relpath(p, ROOT).replace(os.sep, '/')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', default='u16_ml,v131072_ml,u16,v6400,legacy23k,v32768,v131072_xl,v262144_xl',
                    help='要打包的产物（逗号分隔）；空字符串 = 不打词表包')
    ap.add_argument('--version', default='2.0.0')
    ap.add_argument('--no-source', action='store_true')
    ap.add_argument('--no-extensions', action='store_true')
    a = ap.parse_args()
    os.makedirs(DIST, exist_ok=True)
    for name in [x for x in a.artifacts.split(',') if x]:
        d = os.path.join(C.ARTIFACTS, name)
        assert os.path.exists(os.path.join(d, 'tail.bin')), d
        out = os.path.join(DIST, 'openashvoc2-%s-v%s.zip' % (name, a.version))
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for fn in sorted(os.listdir(d)):
                zf.write(os.path.join(d, fn), 'openashvoc2/artifacts/%s/%s' % (name, fn))
        print('%-52s %6.1f MB' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20), flush=True)
    if not a.no_extensions:
        pkg = os.path.join(ROOT, 'openashvoc2')
        fast = os.path.join(pkg, '_fast' + (sysconfig.get_config_var('EXT_SUFFIX') or '.pyd'))
        if os.path.exists(fast):
            out = os.path.join(DIST, 'openashvoc2-fast-cp313-win_amd64-v%s.zip' % a.version)
            with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
                zf.write(fast, 'openashvoc2/openashvoc2/' + os.path.basename(fast))
                zf.writestr('openashvoc2/openashvoc2/README_fast.txt',
                            'C 扩展（只适用于 CPython 3.13 + Windows x64）。把这个目录里的 _fast.cp313-win_amd64.pyd\n'
                            '放到 openashvoc2/openashvoc2/ 下即可（和 tokenizer.py 同级），import 时自动加载。\n'
                            '其它平台用 scripts/build_fast.py 现场编译；没有这个文件也能跑（纯 Python，结果完全相同，只是慢一些）。\n')
            print('%-52s %6.1f MB' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20), flush=True)
        # Rust 单趟编码器：abi3 接口，同一个 _rs.pyd 适用于 Windows x64 上的 CPython 3.9 及以上
        rs = os.path.join(pkg, '_rs.pyd' if os.name == 'nt' else '_rs.abi3.so')
        if os.path.exists(rs):
            plat = sysconfig.get_platform().replace('-', '_').replace('mingw', 'pc-mingw')
            out = os.path.join(DIST, 'openashvoc2-rs-%s-v%s.zip' % (plat, a.version))
            with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
                zf.write(rs, 'openashvoc2/openashvoc2/' + os.path.basename(rs))
                zf.writestr('openashvoc2/openashvoc2/README_rs.txt',
                            'Rust 单趟编码器（%s；abi3 接口，CPython 3.9 及以上通用）。把这个目录里的 %s\n'
                            '放到 openashvoc2/openashvoc2/ 下即可（和 tokenizer.py 同级），import 时自动加载。\n'
                            '编码结果与 C 扩展 / 纯 Python 逐 id 相同；单进程更快，热循环不持有 GIL（多线程可并行编码）。\n'
                            '其它平台用 scripts/build_rs.py 现场编译（需要 Rust 工具链）；没有这个文件也能跑。\n'
                            % (sysconfig.get_platform(), os.path.basename(rs)))
            print('%-52s %6.1f MB' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20), flush=True)
    if not a.no_source:
        out = os.path.join(DIST, 'openashvoc2-source-v%s.zip' % a.version)
        n = 0
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
            for p, arc in source_files():
                zf.write(p, arc)
                n += 1
        print('%-52s %6.1f MB  (%d 个文件)' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20, n), flush=True)
    zips = sorted(p for p in os.listdir(DIST) if p.endswith('.zip'))
    with open(os.path.join(DIST, 'SHA256SUMS.txt'), 'w', encoding='utf-8', newline='\n') as f:
        for fn in zips:
            f.write('%s  %s\n' % (sha256(os.path.join(DIST, fn)), fn))
    print('SHA256SUMS: %d 个 zip，共 %.0f MB' % (len(zips), sum(os.path.getsize(os.path.join(DIST, x)) for x in zips) / 2 ** 20))


if __name__ == '__main__':
    main()
