# -*- coding: utf-8 -*-
"""debug_tf2_path.py — 确认第三批融合在 dmk 的训练前向里真的被走到（小批，约 40 秒）。"""
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from train_ab import build                                         # noqa: E402
import fused_hot_ops as FH                                         # noqa: E402
import open_ash_v3 as O                                            # noqa: E402

assert O._TRITON_FUSE2 and O._FLA_BF16_IN
calls = {'read_mix': 0, 'shared_cast': 0, 'gated_rms_out': 0}
rm, sc, gr_ = FH.read_mix, FH.shared_cast, FH.gated_rms_out


def rm2(*a, **k):
    calls['read_mix'] += 1
    return rm(*a, **k)


def sc2(*a, **k):
    calls['shared_cast'] += 1
    return sc(*a, **k)


def gr2(*a, **k):
    calls['gated_rms_out'] += 1
    return gr_(*a, **k)


FH.read_mix, FH.shared_cast, FH.gated_rms_out = rm2, sc2, gr2
_ref_calls = {'gated_rms_out_ref': 0, 'read_mix_ref': 0}
_gr, _rm = FH.gated_rms_out_ref, FH.read_mix_ref


def gr_ref2(*a, **k):
    _ref_calls['gated_rms_out_ref'] += 1
    return _gr(*a, **k)


def rm_ref2(*a, **k):
    _ref_calls['read_mix_ref'] += 1
    return _rm(*a, **k)


FH.gated_rms_out_ref, FH.read_mix_ref = gr_ref2, rm_ref2
DEV = 'cuda'
torch.manual_seed(2024)
m = build('v53dmk').to(DEV)
m.train()
a = m.decoder_layers[0].self_attention_linear
print('state_split=%s pure_read=%r kv_ogate=%s o_read=%s kv_dh=%s | TRITON_OK=%s' % (
    a.state_split, getattr(a, 'pure_read', None), a.kv_ogate, tuple(a.o_read.shape), a.kv_dh, FH.TRITON_OK))
X = torch.randint(0, 23000, (4, 384), device=DEV)
Y = torch.randint(0, 23000, (4, 384), device=DEV)
AC = torch.autocast('cuda', dtype=torch.bfloat16)
with AC:
    loss, _ = m.forward_loss(X, Y, fused_ce=True)
print('loss %.6f | calls: %s（7 层 → 期望各 7）| 参考实现的回退次数: %s' % (loss.item(), calls, _ref_calls))
a = m.decoder_layers[0].self_attention_linear
print('kv_out_gdn=%s kv_gamma_on=%s d_head=%s | W_out_state.shape=%s' % (a.kv_out_gdn, getattr(a, 'kv_gamma_on', None), a.d_head, tuple(a.W_out_state.shape)))
print('fused2 module is the same object used by the model: %s' % (O._fused2 is FH))
print('DEBUG TF2 PATH DONE')
