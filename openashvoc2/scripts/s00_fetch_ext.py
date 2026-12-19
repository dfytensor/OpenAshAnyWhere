# -*- coding: utf-8 -*-
"""s00_fetch_ext.py — 抓取补充数据集到 openashvoc2/data/ext/（可重复运行，断点续传）。

补充来源（本机 huggingface.co 不可达，用 modelscope / hf-mirror.com）：
  1. Ultra-FineWeb en  part-0001（英文网页，与项目主语料 UFW-zh 同族）   modelscope
  2. wikimedia/wikipedia 20231101.zh train-00002（中文百科）              hf-mirror
  3. bigcode/the-stack-smol-xs（多语言 GitHub 代码，每语言 ~1MB）        hf-mirror
用法：  .venv\\Scripts\\python.exe scripts\\s00_fetch_ext.py [--skip-en]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openashvoc2 import corpus as C  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
EXT = os.path.join(C.DATA, 'ext')
UA = {'User-Agent': 'Mozilla/5.0 (openashvoc2 research; contact: local)'}


def fetch_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.loads(r.read().decode('utf-8'))


def download(url, dst, expect_size=None, chunk=1 << 21):
    """断点续传下载；返回 (路径, 字节数, 秒)。"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + '.part'
    have = os.path.getsize(part) if os.path.exists(part) else 0
    t0 = time.time()
    req = urllib.request.Request(url, headers=dict(UA, **({'Range': 'bytes=%d-' % have} if have else {})))
    with urllib.request.urlopen(req, timeout=120) as r:
        total = None
        cr = r.headers.get('Content-Range')
        if cr and '/' in cr:
            total = int(cr.split('/')[-1])
        elif r.headers.get('Content-Length'):
            total = int(r.headers.get('Content-Length')) + have
        if have and r.status != 206:
            have = 0                      # 服务器不支持续传，重来
        mode = 'ab' if have else 'wb'
        done = have
        last = time.time()
        with open(part, mode) as f:
            while True:
                b = r.read(chunk)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if time.time() - last > 10:
                    print('    %s  %6.1f MB  %5.2f MB/s' % (os.path.basename(dst), done / 2**20, done / 2**20 / (time.time() - t0)), flush=True)
                    last = time.time()
    if total is not None and done != total:
        raise IOError('size mismatch for %s: %d != %d' % (dst, done, total))
    if expect_size and done != expect_size:
        raise IOError('size mismatch for %s: %d != %d' % (dst, done, expect_size))
    os.replace(part, dst)
    return dst, done, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-en', action='store_true', help='跳过 1.3GB 的 UFW-en 分片')
    ap.add_argument('--skip-wiki', action='store_true')
    ap.add_argument('--skip-code', action='store_true')
    a = ap.parse_args()
    os.makedirs(EXT, exist_ok=True)
    log = {}

    if not a.skip_en:
        dst = os.path.join(EXT, 'ufw_en_part0001.parquet')
        if not os.path.exists(dst):
            print('[1/3] Ultra-FineWeb en part-0001 (1.30 GB) from modelscope ...', flush=True)
            p, n, dt = download('https://www.modelscope.cn/datasets/OpenBMB/Ultra-FineWeb/resolve/master/'
                                'data/ultrafineweb_en/ultrafineweb-en-part-0001-of-2048.parquet', dst, expect_size=1300415046)
            log['ufw_en'] = [p, n, round(dt, 1)]
        else:
            log['ufw_en'] = [dst, os.path.getsize(dst), 'cached']
        print('   done:', log['ufw_en'], flush=True)

    if not a.skip_wiki:
        dst = os.path.join(EXT, 'zhwiki_20231101_train-00002.parquet')
        if not os.path.exists(dst):
            print('[2/3] wikipedia zh 20231101 train-00002 (127 MB) from hf-mirror ...', flush=True)
            p, n, dt = download('https://hf-mirror.com/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00002-of-00006.parquet',
                                dst, expect_size=126796358)
            log['zh_wiki'] = [p, n, round(dt, 1)]
        else:
            log['zh_wiki'] = [dst, os.path.getsize(dst), 'cached']
        print('   done:', log['zh_wiki'], flush=True)

    if not a.skip_code:
        print('[3/3] the-stack-smol-xs (multi-language code) from hf-mirror ...', flush=True)
        tree = fetch_json('https://hf-mirror.com/api/datasets/bigcode/the-stack-smol-xs/tree/main/data')
        langs = sorted(t['path'].split('/')[-1] for t in tree if t['type'] == 'directory')
        out_dir = os.path.join(EXT, 'stack_xs')
        os.makedirs(out_dir, exist_ok=True)
        got = []
        for i, lang in enumerate(langs):
            dst = os.path.join(out_dir, lang + '.json')
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                got.append(lang)
                continue
            try:
                p, n, dt = download('https://hf-mirror.com/datasets/bigcode/the-stack-smol-xs/resolve/main/data/%s/data.json' % lang, dst)
                got.append(lang)
            except Exception as e:
                print('   FAIL %s: %s' % (lang, str(e)[:120]), flush=True)
            if (i + 1) % 10 == 0:
                print('   %d/%d languages' % (i + 1, len(langs)), flush=True)
        log['stack_xs_langs'] = got
        log['stack_xs_dir'] = out_dir
        print('   done: %d languages -> %s' % (len(got), out_dir), flush=True)

    json.dump(log, open(os.path.join(EXT, 'fetch_log.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('ALL DONE', json.dumps({k: (v if k != 'stack_xs_langs' else len(v)) for k, v in log.items()}, ensure_ascii=False)[:600])


if __name__ == '__main__':
    main()
