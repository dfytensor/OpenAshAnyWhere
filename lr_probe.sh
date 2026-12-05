#!/bin/bash
# lr_probe.sh — Muon 学习率探测（--optim dmuon 接入后、正式 80k 之前；v53dmp）
#   4 个 3000 步的短程 run，全部用 80k 步的调度形状（--steps 80000 + --stop_after 3000：前 3000 步学习率贴近峰值，
#   与正式训练的前段一致），每 1000 步验证一次并存续训档；日志随续训存档落盘（resume_latest.pt 里的 'log'）。
#     adamw        : --optim adamw（lr 3e-4，现行配方）          —— 同步数的参照
#     muon0.01 / muon0.02 / muon0.04 : --optim dmuon，Muon 组峰值学习率 0.01 / 0.02（DMuon 默认）/ 0.04；AdamW 组仍 3e-4
#   这是给我们自己的配方选超参（GDN 基线未调参，如实披露）。约 4 × 28 分钟。
#   每个探测可续跑（WSL 被拆后自动从最近的存档接着跑，最多 6 次）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
T=/mnt/e/OpenASH_loom/lr_probe
mkdir -p "$T"
ST="$T/status.txt"
C="--arch v53dmp --steps 80000 --stop_after 3000 --resume_every 1000 --eval_every 1000 --warmup 800 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_1270238_384.pt"
run_probe() {   # $1 名称  $2 优化器参数
  local name="$1" flags="$2" attempt=0
  while [ $attempt -lt 6 ]; do
    attempt=$((attempt + 1))
    local extra=()
    [ -f "$T/$name/resume_latest.pt" ] && extra=(--resume_from "$T/$name/resume_latest.pt")
    echo "PROBE $name attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py $C $flags "${extra[@]}" --out "$T/$name" >> "$T/$name.log" 2>&1; rc=$?
    echo "PROBE $name attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
    [ $rc -eq 0 ] && { echo "PROBE $name done" >> "$ST"; return 0; }
    if [ -f "$T/$name/resume_latest.pt" ]; then
      local step
      step=$(wsl_venv/bin/python -c "import torch; print(int(torch.load('$T/$name/resume_latest.pt', map_location='cpu', weights_only=True)['step']))" 2>/dev/null)
      [ "$step" = "3000" ] && { echo "PROBE $name done (resume state already at step 3000)" >> "$ST"; return 0; }
    fi
    sleep 60
  done
  echo "PROBE $name FAILED after 6 attempts" >> "$ST"
  return 1
}
for spec in "adamw:--optim adamw" "muon0.01:--optim dmuon --muon_lr 0.01" "muon0.02:--optim dmuon --muon_lr 0.02" "muon0.04:--optim dmuon --muon_lr 0.04"; do
  name="${spec%%:*}"; flags="${spec#*:}"
  if grep -q "PROBE $name done" "$ST" 2>/dev/null && [ -f "$T/$name/resume_latest.pt" ]; then echo "skip $name (done)"; continue; fi
  run_probe "$name" "$flags" || { echo "LR PROBE CHAIN FAILED at $name $(date '+%F %T')" >> "$ST"; exit 1; }
done
wsl_venv/bin/python - > lr_probe.out 2>&1 <<'EOF'
import json, math, sys, torch
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/lr_probe'
rows = {}
for name in ('adamw', 'muon0.01', 'muon0.02', 'muon0.04'):
    try:
        st = torch.load('%s/%s/resume_latest.pt' % (T, name), map_location='cpu', weights_only=True)
        rows[name] = st['log']
    except Exception as e:
        print(name, 'no resume state:', repr(e)[:80])
print('=== v53dmp, 80k 调度形状下的前 3000 步：验证 ppl（每 1000 步）与训练 loss（每 1000 步处）===')
print('%-9s | %-26s | %-22s | %s' % ('optimizer', 'val ppl @1000/@2000/@3000', 'train loss @1000/@2000/@3000', 'ms/step'))
for name, lg in rows.items():
    val = {r['step']: math.exp(r['val_loss']) for r in lg if 'val_loss' in r}
    tr = {r['step']: r['loss'] for r in lg}
    ms = lg[-1]['ms_per_step']
    print('%-9s | %-26s | %-22s | %.0f' % (name, '/'.join('%.2f' % val[s] for s in (1000, 2000, 3000) if s in val),
                                        '/'.join('%.3f' % tr[s] for s in (1000, 2000, 3000) if s in tr), ms))
print('LR PROBE DONE')
EOF
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /' lr_probe.out
echo "LR PROBE CHAIN DONE $(date '+%F %T')" >> "$ST"
