# -*- coding: utf-8 -*-
"""build_rs.py — 编译 Rust 单趟编码器 openashvoc2._rs（源码在 rs/ 目录）。

它把 rjieba 分词、字母成词、前导空格贴词、短语回并、单元 → id 放在一趟 Rust 代码里做完，中间不创建 Python 对象，
热循环释放 GIL。没有它时包照常运行（C 扩展 → 纯 Python），编码结果逐 id 相同，只是慢一些。

需要：
  * Rust 工具链（cargo）。Windows 上没有的话装到用户目录即可：
        Invoke-WebRequest https://win.rustup.rs/x86_64 -OutFile rustup-init.exe; .\\rustup-init.exe -y --profile minimal
  * C 编译器 / 链接器：Windows 用 MSVC Build Tools（脚本自己找 vcvars64.bat），其它平台需要 cc。

产物：openashvoc2/openashvoc2/_rs.pyd（Windows）或 _rs.abi3.so；abi3 接口，同一个二进制适用于 Python 3.9 及以上。
用法：  .venv\\Scripts\\python.exe scripts\\build_rs.py            # 编译
       .venv\\Scripts\\python.exe scripts\\build_rs.py --check    # 只报告扩展是否可用
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'openashvoc2')
RS = os.path.join(ROOT, 'rs')
TARGET = os.path.join(ROOT, 'build', 'rs')
OUT = os.path.join(PKG, '_rs.pyd' if os.name == 'nt' else '_rs.abi3.so')


def find_cargo():
    c = os.environ.get('CARGO')
    if c and os.path.exists(c):
        return c
    w = shutil.which('cargo')
    if w:
        return w
    for p in (os.path.join(os.path.expanduser('~'), '.cargo', 'bin', 'cargo.exe'),
              os.path.join(os.path.expanduser('~'), '.cargo', 'bin', 'cargo')):
        if os.path.exists(p):
            return p
    return None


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


def check():
    code = ("import sys; sys.path.insert(0, %r)\n"
            "try:\n"
            "    from openashvoc2 import _rs\n"
            "    print(_rs.__file__)\n"
            "except ImportError as e:\n"
            "    print('IMPORT FAILED:', e)\n") % ROOT
    r = subprocess.run([sys.executable, '-X', 'utf8', '-c', code], capture_output=True, text=True, encoding='utf-8')
    return r.stdout.strip()


def main():
    if '--check' in sys.argv:
        print('rs extension:', check() or 'not available')
        return
    cargo = find_cargo()
    if cargo is None:
        raise SystemExit('找不到 cargo（Rust 工具链）；装法见本文件开头的说明，或者不编译（包照常可用）')
    os.makedirs(TARGET, exist_ok=True)
    args = [cargo, 'build', '--release', '--target-dir', TARGET] + (['--locked'] if os.path.exists(os.path.join(RS, 'Cargo.lock')) else [])
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    if os.name == 'nt':
        vcvars = find_vcvars()
        if vcvars is None:
            raise SystemExit('找不到 MSVC Build Tools（vcvars64.bat）；Rust 的 msvc 目标需要它的链接器')
        # 整条命令行作为一个字符串交给 cmd.exe（/s /c "..."），否则 subprocess 会把里面的引号转义成 \" ，cmd 不认
        cmdline = 'cmd.exe /d /s /c "call "%s" >nul && set "PYO3_PYTHON=%s" && "%s" %s"' % (
            vcvars, sys.executable, cargo, ' '.join('"%s"' % a if ' ' in a else a for a in args[1:]))
        print(cmdline)
        r = subprocess.run(cmdline, cwd=RS, env=env)
    else:
        r = subprocess.run(args, cwd=RS, env=env)
    if r.returncode != 0:
        raise SystemExit('cargo build 失败（exit %d）' % r.returncode)
    art = None
    for name in ('_rs.dll', '_rs.so', 'lib_rs.so', '_rs.dylib'):
        p = os.path.join(TARGET, 'release', name)
        if os.path.exists(p):
            art = p
            break
    if art is None:
        raise SystemExit('找不到编译产物（build/rs/release/_rs.*）')
    try:
        shutil.copyfile(art, OUT)
    except PermissionError:
        raise SystemExit('%s 正被其它进程占用，关掉加载了它的 Python 进程后再编译' % OUT)
    print('built', OUT, os.path.getsize(OUT), 'bytes')
    print('rs extension:', check() or 'IMPORT FAILED')


if __name__ == '__main__':
    main()
