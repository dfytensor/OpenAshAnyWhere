#!/bin/bash
# test_optim_integration.sh — 优化器接入训练脚本后的两项回归（GPU 空闲时跑；约 15 分钟）
#   1) AdamW 默认路径：工作区 train_ab.py 对 git HEAD 版，同参数 120 步，最终权重与日志逐位相同（定律 #5）
#   2) --optim dmuon 的续训等价：不中断 300 步 对 150 步 + 续训 150 步，最终权重逐位相同、日志逐步相同
#   3) 顺带：同样 300 步里 AdamW 与 DMuon 的 loss 轨迹（lr 0.02 的第一眼 sanity）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_step" > /dev/null; then echo "REFUSING: a training / profiling process is alive"; exit 3; fi
T=/mnt/e/OpenASH_loom/optim_test
rm -rf "$T"; mkdir -p "$T"
git -c core.autocrlf=true show HEAD:train_ab.py > _train_ab_head.py
COMMON="--arch v53dmk --warmup 50 --eval_every 120 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt"
echo "1a) HEAD train_ab.py, 120 steps, AdamW  start $(date '+%T')"
wsl_venv/bin/python -u _train_ab_head.py $COMMON --steps 120 --out "$T/head" > "$T/head.log" 2>&1; echo "   exit=$? $(date '+%T')"
echo "1b) working-tree train_ab.py, same  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $COMMON --steps 120 --out "$T/new" > "$T/new.log" 2>&1; echo "   exit=$? $(date '+%T')"

DM="--optim dmuon --muon_lr 0.02"
C2="--arch v53dmp --warmup 50 --eval_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt"
echo "2a) dmuon 300 steps uninterrupted  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 $DM --steps 300 --out "$T/dm_a" > "$T/dm_a.log" 2>&1; echo "   exit=$? $(date '+%T')"
echo "2b) dmuon: 150 steps then crash-emulated exit  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 $DM --steps 300 --resume_every 150 --stop_after 150 --out "$T/dm_b" > "$T/dm_b1.log" 2>&1; echo "   exit=$? $(date '+%T')"
echo "2c) dmuon: resume -> 300  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 $DM --steps 300 --resume_every 150 --resume_from "$T/dm_b/resume_latest.pt" --out "$T/dm_b" > "$T/dm_b2.log" 2>&1; echo "   exit=$? $(date '+%T')"
echo "3) adamw 300 steps on v53dmp (same arch, for the loss-trajectory sanity)  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 --steps 300 --out "$T/ad_a" > "$T/ad_a.log" 2>&1; echo "   exit=$? $(date '+%T')"
rm -f _train_ab_head.py

wsl_venv/bin/python - <<'EOF'
import json, sys, torch
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/optim_test'
def sd(d):
    return torch.load('%s/%s/model.pt' % (T, d), map_location='cpu', weights_only=True)
def lg(d):
    return json.load(open('%s/%s/train_log.json' % (T, d), encoding='utf-8'))
print('=== 1) AdamW path: working tree vs HEAD (120 steps) ===')
a, b = sd('head'), sd('new')
print('bitwise equal weights:', all(torch.equal(a[k], b[k]) for k in a) and list(a) == list(b))
la, lb = lg('head')['log'], lg('new')['log']
print('logged loss identical at every step:', all(x['loss'] == y['loss'] and x['lr'] == y['lr'] and x.get('val_loss') == y.get('val_loss') for x, y in zip(la, lb)), '| val ppl %.2f vs %.2f' % (__import__('math').exp(la[-1]['val_loss']), __import__('math').exp(lb[-1]['val_loss'])))
print('=== 2) dmuon resume equivalence (300 = 150 + 150) ===')
a, b = sd('dm_a'), sd('dm_b')
la, lb = lg('dm_a')['log'], lg('dm_b')['log']
print('bitwise equal weights:', all(torch.equal(a[k], b[k]) for k in a) and list(a) == list(b))
print('log identical (loss / lr / muon_lr / val):', [x['step'] for x in la] == [x['step'] for x in lb] and all(x['loss'] == y['loss'] and x['lr'] == y['lr'] and x['muon_lr'] == y['muon_lr'] and x.get('val_loss') == y.get('val_loss') for x, y in zip(la, lb)))
print('=== 3) first 300 steps on v53dmp: AdamW (lr 3e-4) vs DMuon (muon_lr 0.02, adamw 3e-4) ===')
la, lb = lg('ad_a')['log'], lg('dm_a')['log']
import math
print('%6s %12s %12s   %s' % ('step', 'AdamW', 'DMuon', 'muon_lr'))
for x, y in zip(la, lb):
    print('%6d %12.4f %12.4f   %.2e' % (x['step'], x['loss'], y['loss'], y['muon_lr']))
va = [x['val_loss'] for x in la if 'val_loss' in x]; vb = [x['val_loss'] for x in lb if 'val_loss' in x]
if va and vb:
    print('val ppl @300: AdamW %.3f | DMuon %.3f' % (math.exp(va[-1]), math.exp(vb[-1])))
print('OPTIM INTEGRATION TEST DONE')
EOF
grep -h "^\[dmuon\]" "$T/dm_a.log" | head -2
echo "finished $(date '+%T')"
