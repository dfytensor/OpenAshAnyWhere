# -*- coding: utf-8 -*-
"""introspect_prof.py — 只读：当前 torch 版本里 profiler 事件对象的属性名（写报表代码前核对 API）"""
import sys

import torch
from torch.autograd.profiler_util import FunctionEvent, FunctionEventAvg

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
print('torch', torch.__version__, '| cuda', torch.version.cuda)
print('FunctionEvent:', sorted(a for a in dir(FunctionEvent) if not a.startswith('_')))
print('FunctionEventAvg:', sorted(a for a in dir(FunctionEventAvg) if 'time' in a or a in ('key', 'count')))
