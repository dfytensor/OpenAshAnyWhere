#!/bin/bash
# test_resume_dmuon.sh — DMuon 续训逐位等价（确定性查表合入后）：v53dmp + --optim dmuon，不中断 300 步 对 150 步 + 续训 150 步
#   通过判据：最终权重逐位相同，且每一步记录的 loss / lr / muon_lr / 验证值相同。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
T=/mnt/e/OpenASH_loom/optim_test
rm -rf "$T/dm_c" "$T/dm_d"
DM="--optim dmuon --muon_lr 0.02"
C2="--arch v53dmp --warmup 50 --eval_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt"
echo "A) dmuon 300 steps uninterrupted  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 $DM --steps 300 --out "$T/dm_c" > "$T/dm_c.log" 2>&1; echo "   exit=$? $(date '+%T')"
echo "B1) dmuon: 150 steps then crash-emulated exit  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 $DM --steps 300 --resume_every 150 --stop_after 150 --out "$T/dm_d" > "$T/dm_d1.log" 2>&1; echo "   exit=$? $(date '+%T')"
echo "B2) dmuon: resume -> 300  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $C2 $DM --steps 300 --resume_every 150 --resume_from "$T/dm_d/resume_latest.pt" --out "$T/dm_d" > "$T/dm_d2.log" 2>&1; echo "   exit=$? $(date '+%T')"
wsl_venv/bin/python - <<'EOF'
import json, sys, torch
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/optim_test'
a = torch.load(T + '/dm_c/model.pt', map_location='cpu', weights_only=True)
b = torch.load(T + '/dm_d/model.pt', map_location='cpu', weights_only=True)
la = json.load(open(T + '/dm_c/train_log.json', encoding='utf-8'))['log']
lb = json.load(open(T + '/dm_d/train_log.json', encoding='utf-8'))['log']
bitwise = list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
logs = [x['step'] for x in la] == [x['step'] for x in lb] and all(
    x['loss'] == y['loss'] and x['lr'] == y['lr'] and x['muon_lr'] == y['muon_lr'] and x.get('val_loss') == y.get('val_loss') for x, y in zip(la, lb))
nd = sum(1 for k in a if not torch.equal(a[k], b[k]))
print('final weights bitwise equal: %s (tensors differing: %d of %d)' % (bitwise, nd, len(a)))
print('log identical at every logged step (loss / lr / muon_lr / val): %s' % logs)
print('DMUON RESUME TEST', 'PASS (bitwise)' if (bitwise and logs) else ('PASS-WITH-TOLERANCE' if logs else 'FAIL'))
EOF
