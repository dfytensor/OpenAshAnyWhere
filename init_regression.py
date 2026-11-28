# -*- coding: utf-8 -*-
"""init_regression.py — 初始化级回归测试（定律 #5 的补全）

基于旧 checkpoint 的回归探针（kr 9.60 复现等）对"初始化被改动"是盲的：加载权重后初值不参与前向。
2026-11-22 的 kv_decay_grad 补丁就以此方式静默覆盖了 kv_decay_spread 初始化，直到 11-28 才被发现。
本工具对注册表里每个变体全新构建（CPU，seed 2024），对全部参数的名字/形状/取值做 SHA-256。

用法：
  python init_regression.py save   <baseline.json>   # 写基线
  python init_regression.py check  <baseline.json>   # 比对，任一变体不同则退出码 1
"""
import hashlib
import json
import re
import sys

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, r'/mnt/f/OpenASH2605')


def arch_hashes():
    import train_ab
    keys = re.findall(r"if arch == '([A-Za-z0-9_]+)':", open(train_ab.__file__, encoding='utf-8').read())
    out = {}
    for k in dict.fromkeys(keys):
        try:
            torch.manual_seed(2024)
            m = train_ab.build(k)
            h = hashlib.sha256()
            n = 0
            for name, p in m.named_parameters():
                h.update(name.encode())
                h.update(str(tuple(p.shape)).encode())
                h.update(p.detach().contiguous().numpy().tobytes())
                n += p.numel()
            for name, b in m.named_buffers():
                if b is not None and not isinstance(b, (tuple, list)):
                    h.update(('buf:' + name).encode())
                    h.update(str(tuple(b.shape)).encode())
                    h.update(b.detach().cpu().contiguous().numpy().tobytes())
            out[k] = {'sha256': h.hexdigest(), 'params': n}
            del m
        except Exception as e:                      # 某些键可能依赖已归档的配置；记录而不中断
            out[k] = {'error': repr(e)[:200]}
    return out


if __name__ == '__main__':
    mode, path = sys.argv[1], sys.argv[2]
    cur = arch_hashes()
    if mode == 'save':
        json.dump(cur, open(path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        print('baseline saved: %d archs -> %s' % (len(cur), path))
    else:
        base = json.load(open(path, encoding='utf-8'))
        bad = 0
        for k in sorted(set(base) | set(cur)):
            a, b = base.get(k), cur.get(k)
            if a is None:
                print('  NEW      %-14s %s' % (k, (b or {}).get('sha256', (b or {}).get('error'))[:16]))
            elif b is None:
                print('  MISSING  %s' % k); bad += 1
            elif a.get('sha256') != b.get('sha256'):
                print('  CHANGED  %-14s params %s -> %s' % (k, a.get('params'), b.get('params'))); bad += 1
        print('init regression: %d archs compared, %d differ' % (len(set(base) | set(cur)), bad))
        sys.exit(1 if bad else 0)
