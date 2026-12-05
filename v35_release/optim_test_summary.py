# -*- coding: utf-8 -*-
"""optim_test_summary.py — test_optim_integration.sh 的汇总（独立成文件，便于中断后单独重跑）"""
import json
import math
import sys

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/optim_test'


def sd(d):
    return torch.load('%s/%s/model.pt' % (T, d), map_location='cpu', weights_only=True)


def lg(d):
    return json.load(open('%s/%s/train_log.json' % (T, d), encoding='utf-8'))


print('=== 1) AdamW path: working tree vs HEAD (120 steps) ===')
a, b = sd('head'), sd('new')
print('bitwise equal weights:', list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a))
la, lb = lg('head')['log'], lg('new')['log']
print('logged loss identical at every step:', all(x['loss'] == y['loss'] and x['lr'] == y['lr'] and x.get('val_loss') == y.get('val_loss') for x, y in zip(la, lb)),
      '| val ppl %.2f vs %.2f' % (math.exp(la[-1]['val_loss']), math.exp(lb[-1]['val_loss'])))
print('=== 2) dmuon resume equivalence (300 = 150 + 150) ===')
a, b = sd('dm_a'), sd('dm_b')
la, lb = lg('dm_a')['log'], lg('dm_b')['log']
print('bitwise equal weights:', list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a))
print('log identical (loss / lr / muon_lr / val):', [x['step'] for x in la] == [x['step'] for x in lb]
      and all(x['loss'] == y['loss'] and x['lr'] == y['lr'] and x['muon_lr'] == y['muon_lr'] and x.get('val_loss') == y.get('val_loss') for x, y in zip(la, lb)))
print('=== 3) first 300 steps on v53dmp: AdamW (lr 3e-4) vs DMuon (muon_lr 0.02, adamw 3e-4) ===')
la, lb = lg('ad_a')['log'], lg('dm_a')['log']
print('%6s %12s %12s   %s' % ('step', 'AdamW', 'DMuon', 'muon_lr'))
for x, y in zip(la, lb):
    print('%6d %12.4f %12.4f   %.2e' % (x['step'], x['loss'], y['loss'], y['muon_lr']))
va = [x['val_loss'] for x in la if 'val_loss' in x]
vb = [x['val_loss'] for x in lb if 'val_loss' in x]
if va and vb:
    print('val ppl @300: AdamW %.3f | DMuon %.3f' % (math.exp(va[-1]), math.exp(vb[-1])))
print('OPTIM INTEGRATION TEST DONE')
