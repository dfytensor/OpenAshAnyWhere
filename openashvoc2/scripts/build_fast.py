# -*- coding: utf-8 -*-
"""build_fast.py — 编译 openashvoc2/_fast 的 C 扩展（短语回并 + id 映射两个热点循环）。

没有这个扩展时包也能用（自动退回纯 Python，结果完全相同），有它时编码快 2–3 倍。
产物名带 ABI 标签（如 _fast.cp313-win_amd64.pyd），换 Python 版本不会被误加载。

  Windows：需要 MSVC Build Tools（cl.exe；脚本自己找 vcvars64.bat 配环境）
  Linux / macOS：需要 cc（gcc 或 clang）
用法：  .venv\\Scripts\\python.exe scripts\\build_fast.py
      .venv\\Scripts\\python.exe scripts\\build_fast.py --check     # 只报告扩展是否可用
"""
import glob
import os
import subprocess
import sys
import sysconfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'openashvoc2')
SRC = os.path.join(PKG, '_fast.c')
EXT = sysconfig.get_config_var('EXT_SUFFIX') or ('.pyd' if os.name == 'nt' else '.so')
OUT = os.path.join(PKG, '_fast' + EXT)


def find_vcvars():
    vswhere = os.path.join(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'),
                           'Microsoft Visual Studio', 'Installer', 'vswhere.exe')
    if os.path.exists(vswhere):
        r = subprocess.run([vswhere, '-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                            '-property', 'installationPath'], capture_output=True, text=True)
        for base in r.stdout.split('\n'):
            p = os.path.join(base.strip(), 'VC', 'Auxiliary', 'Build', 'vcvars64.bat')
            if os.path.exists(p):
                return p
    for p in glob.glob(r'C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat'):
        return p
    return None


def build_windows():
    vcvars = find_vcvars()
    if vcvars is None:
        raise SystemExit('找不到 MSVC Build Tools（vcvars64.bat）；装 "Desktop development with C++" 或用纯 Python 版')
    include = sysconfig.get_paths()['include']
    libdir = os.path.join(sys.base_prefix, 'libs')
    lib = 'python%d%d.lib' % (sys.version_info[0], sys.version_info[1])
    tmp = os.path.join(os.environ.get('TEMP', '.'), 'openashvoc2_build')
    os.makedirs(tmp, exist_ok=True)
    obj = os.path.join(tmp, '_fast.obj')
    # 整条命令行作为一个字符串交给 cmd.exe（/s /c "..."），否则 subprocess 会把里面的引号转义成 \" ，cmd 不认
    cmdline = ('cmd.exe /d /s /c "call "%s" >nul && cl /nologo /LD /O2 /fp:precise /MD /utf-8 /W3 /I"%s" /Fo"%s" /Fe"%s" "%s" /link /LIBPATH:"%s" %s"'
               % (vcvars, include, obj, OUT, SRC, libdir, lib))
    print(cmdline)
    r = subprocess.run(cmdline, cwd=tmp)
    if r.returncode != 0:
        raise SystemExit('cl.exe 失败（exit %d）' % r.returncode)
    for f in glob.glob(os.path.join(PKG, '_fast*.exp')) + glob.glob(os.path.join(PKG, '_fast*.lib')) + glob.glob(os.path.join(PKG, '_fast*.obj')):
        os.remove(f)
    return OUT


def build_posix():
    cc = os.environ.get('CC', 'cc')
    include = sysconfig.get_paths()['include']
    # -ffp-contract=off：ghead_dp 的代价计算要与纯 Python 版逐位相同（不做 FMA 融合）
    r = subprocess.run([cc, '-shared', '-fPIC', '-O2', '-ffp-contract=off', '-fvisibility=hidden', '-I', include, SRC, '-o', OUT])
    if r.returncode != 0:
        raise SystemExit('%s 失败（exit %d）' % (cc, r.returncode))
    return OUT


def check():
    sys.path.insert(0, ROOT)
    try:
        from openashvoc2 import _fast
        return _fast.__file__
    except ImportError as e:
        return None


if __name__ == '__main__':
    if '--check' in sys.argv:
        print('fast extension:', check() or 'not available (pure Python)')
    else:
        if os.name == 'nt':
            out = build_windows()
        else:
            out = build_posix()
        print('built', out, os.path.getsize(out), 'bytes')
        print('fast extension:', check() or 'IMPORT FAILED')
