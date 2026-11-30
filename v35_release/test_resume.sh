#!/bin/bash
# test_resume.sh — 续训等价性实测：不中断 300 步 (A) 对 150 步 + 续训 150 步 (B)
#   比对：日志里每个记录点的 loss / lr；最终权重是否逐位相同。输出写 resume_test.out
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=/mnt/e/OpenASH_loom/resume_test
rm -rf "$T/B"; mkdir -p "$T/A" "$T/B"
COMMON="--arch v53dms --warmup 50 --eval_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt"
if [ -f "$T/A/model.pt" ]; then
  echo "A: reusing the uninterrupted 300-step run from the previous test pass"
else
  echo "A: 300 steps uninterrupted  start $(date '+%T')"
  wsl_venv/bin/python -u train_ab.py $COMMON --steps 300 --out "$T/A" > "$T/a.log" 2>&1; echo "A exit=$? $(date '+%T')"
fi
echo "B1: 300-step schedule, crash-emulated exit after the step-150 resume save  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $COMMON --steps 300 --resume_every 150 --stop_after 150 --out "$T/B" > "$T/b1.log" 2>&1; echo "B1 exit=$? $(date '+%T')"
echo "B2: resume -> 300 steps  start $(date '+%T')"
wsl_venv/bin/python -u train_ab.py $COMMON --steps 300 --resume_every 150 --resume_from "$T/B/resume_latest.pt" --out "$T/B" > "$T/b2.log" 2>&1; echo "B2 exit=$? $(date '+%T')"
grep -E "resumed from|resume state saved" "$T/b1.log" "$T/b2.log" | cut -c1-200
wsl_venv/bin/python - <<'EOF'
import json
import sys
import torch
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/resume_test'
a = json.load(open(T + '/A/train_log.json', encoding='utf-8'))['log']
b = json.load(open(T + '/B/train_log.json', encoding='utf-8'))['log']
print('A entries:', [(r['step'], round(r['loss'], 6), r.get('val_loss')) for r in a])
print('B entries:', [(r['step'], round(r['loss'], 6), r.get('val_loss')) for r in b])
same_log = ([r['step'] for r in a] == [r['step'] for r in b]
            and all(x['loss'] == y['loss'] and x['lr'] == y['lr'] and x.get('val_loss') == y.get('val_loss') for x, y in zip(a, b)))
sa = torch.load(T + '/A/model.pt', map_location='cpu', weights_only=True)
sb = torch.load(T + '/B/model.pt', map_location='cpu', weights_only=True)
worst = max((sa[k].float() - sb[k].float()).abs().max().item() for k in sa)
scale = max(sa[k].float().abs().max().item() for k in sa)
bitwise = all(torch.equal(sa[k], sb[k]) for k in sa)
print('log identical (loss / lr / val at every logged step):', same_log)
print('final weights: max abs diff %.3e (largest weight scale %.3f) | bitwise equal: %s' % (worst, scale, bitwise))
print('RESUME TEST', 'PASS' if (same_log and bitwise) else ('PASS-WITH-TOLERANCE' if same_log and worst < 1e-6 else 'FAIL'))
EOF
echo "resume test finished $(date '+%T')"
