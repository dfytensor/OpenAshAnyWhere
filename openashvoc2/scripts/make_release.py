# -*- coding: utf-8 -*-
"""make_release.py — 打 Release 资产：词表产物压缩包（每个产物一个 zip，解压到 openashvoc2/ 目录即可用）、
Windows 预编译的 C 扩展、源码快照、SHA256 校验文件。产物目录 dist/（不进库）。
用法：  .venv\\Scripts\\python.exe scripts\\make_release.py [--artifacts u16_ml,v131072_ml,u16,...] [--skip-source]
"""
import argparse
import hashlib
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, 'dist')
SRC_ZIP_EXCLUDE_DIRS = {'artifacts', '__pycache__', '.venv', 'data', 'dist', 'build'}
SRC_ZIP_EXCLUDE_EXT = {'.pyc', '.pyd', '.so', '.pkl', '.npz', '.npy', '.bin'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def zip_dir(zf, src_dir, arc_prefix, skip=()):
    for d, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(x for x in dirs if x not in skip)
        for fn in sorted(files):
            p = os.path.join(d, fn)
            zf.write(p, arc_prefix + os.path.relpath(p, src_dir).replace(os.sep, '/'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', default='u16_ml,v131072_ml,u16,v6400,legacy23k,v32768')
    ap.add_argument('--version', default='2.0.0')
    ap.add_argument('--skip-source', action='store_true')
    a = ap.parse_args()
    os.makedirs(DIST, exist_ok=True)
    made = []
    for name in [x for x in a.artifacts.split(',') if x]:
        d = os.path.join(C.ARTIFACTS, name)
        assert os.path.exists(os.path.join(d, 'tail.bin')), d
        out = os.path.join(DIST, 'openashvoc2-%s-v%s.zip' % (name, a.version))
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zip_dir(zf, d, 'openashvoc2/artifacts/%s/' % name)
        made.append(out)
        print('%-52s %6.1f MB' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20), flush=True)
    import sysconfig
    pyd = os.path.join(ROOT, 'openashvoc2', '_fast' + (sysconfig.get_config_var('EXT_SUFFIX') or '.pyd'))
    if os.path.exists(pyd):
        out = os.path.join(DIST, 'openashvoc2-fast-cp313-win_amd64-v%s.zip' % a.version)
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.write(pyd, 'openashvoc2/openashvoc2/' + os.path.basename(pyd))
            zf.writestr('openashvoc2/openashvoc2/README_fast.txt',
                        'C 扩展（只适用于 CPython 3.13 + Windows x64）。把这个目录里的 _fast.cp313-win_amd64.pyd\n'
                        '放到 openashvoc2/openashvoc2/ 下即可（和 tokenizer.py 同级），import 时自动加载。\n'
                        '其它平台用 scripts/build_fast.py 现场编译；没有这个文件也能跑（纯 Python，结果完全相同，只是慢一些）。\n')
        made.append(out)
        print('%-52s %6.1f MB' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20), flush=True)
    # Rust 单趟编码器：abi3 接口，同一个 _rs.pyd 适用于 Windows x64 上的 CPython 3.9 及以上
    rs = os.path.join(ROOT, 'openashvoc2', '_rs.pyd' if os.name == 'nt' else '_rs.abi3.so')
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
        made.append(out)
        print('%-52s %6.1f MB' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20), flush=True)
    if not a.skip_source:
        out = os.path.join(DIST, 'openashvoc2-source-v%s.zip' % a.version)
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
            zip_dir(zf, ROOT, 'openashvoc2/', skip=SRC_ZIP_EXCLUDE_DIRS)
        # 过滤掉不该进的文件（上面按目录跳过了大部分；这里重建一遍只留白名单外的小文件）
        with zipfile.ZipFile(out) as zf0:
            keep = [i for i in zf0.infolist() if not (i.filename.endswith(tuple(SRC_ZIP_EXCLUDE_EXT)) and not i.filename.endswith('_fast.c'))]
            with zipfile.ZipFile(out + '.tmp', 'w', zipfile.ZIP_DEFLATED) as zf:
                for i in keep:
                    zf.writestr(i, zf0.read(i.filename))
        os.replace(out + '.tmp', out)
        made.append(out)
        print('%-52s %6.1f MB' % (os.path.basename(out), os.path.getsize(out) / 2 ** 20), flush=True)
    with open(os.path.join(DIST, 'SHA256SUMS.txt'), 'w', encoding='utf-8', newline='\n') as f:
        for p in made:
            f.write('%s  %s\n' % (sha256(p), os.path.basename(p)))
    print('assets:', len(made), 'total %.1f MB' % (sum(os.path.getsize(p) for p in made) / 2 ** 20))


if __name__ == '__main__':
    main()
