#!/bin/bash
# num_probe_bf16.sh — 数值路径配对探测：v53dmk 的前 3000 步（80k 调度形状，参数与 lr_probe.sh 相同），两条臂同 span 同种子，
#   只有数值路径不同：
#     chain : 现行链的配置（OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1）
#     fast  : chain + 两个新加速项（OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1）
#   参照：lr_probe.out 里「只差交叉熵反向数值路径」的一对（muon0.02 对 muon0.02ce）在 1000 / 2000 / 3000 步的验证 ppl
#   相差 −1.31% / +0.22% / +1.02%——那是数值路径本身在 3000 步上造成的离散量级。
#   每条臂可续跑（从最近的续训存档接着跑，最多 6 次）。产物是一次性的，放 F: 盘临时目录 tmp_num_probe/，约 35 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
T=/mnt/f/OpenASH2605/tmp_num_probe
mkdir -p "$T"
ST="$T/status.txt"
echo "num probe start $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)" >> "$ST"
C="--arch v53dmk --steps 80000 --stop_after 3000 --resume_every 1000 --eval_every 1000 --warmup 800 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_1270238_384.pt --optim adamw"
run_arm() {   # $1 名称  $2 = 1 时打开两个新加速项
  local name="$1" attempt=0
  export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1
  if [ "$2" = "1" ]; then export OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1; else unset OPENASH_FLA_BF16_IN OPENASH_CE_BF16_GEMM; fi
  while [ $attempt -lt 6 ]; do
    attempt=$((attempt + 1))
    local extra=() step=none
    if [ -f "$T/$name/resume_latest.pt" ]; then
      step=$(wsl_venv/bin/python -c "import torch; print(int(torch.load('$T/$name/resume_latest.pt', map_location='cpu', weights_only=True)['step']))" 2>/dev/null)
      [ "$step" = "3000" ] && { echo "ARM $name done (resume state already at step 3000)" >> "$ST"; return 0; }
      extra=(--resume_from "$T/$name/resume_latest.pt")
    fi
    echo "ARM $name attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py $C "${extra[@]}" --out "$T/$name" >> "$T/$name.log" 2>&1; rc=$?
    echo "ARM $name attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
    [ $rc -eq 0 ] && { echo "ARM $name done" >> "$ST"; return 0; }
    sleep 60
  done
  echo "ARM $name FAILED after 6 attempts" >> "$ST"
  return 1
}
run_arm chain 0 || { echo "NUM PROBE FAILED at chain $(date '+%F %T')" >> "$ST"; exit 1; }
run_arm fast 1 || { echo "NUM PROBE FAILED at fast $(date '+%F %T')" >> "$ST"; exit 1; }
wsl_venv/bin/python - > "$T/summary.out" 2>&1 <<'EOF'
import math
import sys
import torch
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/f/OpenASH2605/tmp_num_probe'
rows = {}
for name in ('chain', 'fast'):
    try:
        st = torch.load('%s/%s/resume_latest.pt' % (T, name), map_location='cpu', weights_only=True)
        rows[name] = st['log']
    except Exception as e:
        print(name, 'no resume state:', repr(e)[:100])


def val(lg):
    return {r['step']: r['val_loss'] for r in lg if 'val_loss' in r}


def tr(lg):
    return {r['step']: r['loss'] for r in lg}


print('=== v53dmk，80k 调度形状下的前 3000 步：验证 ppl（每 1000 步）与训练 loss（每 1000 步处）===')
for name, lg in rows.items():
    v, t = val(lg), tr(lg)
    print('%-6s | val ppl @1000/@2000/@3000: %-26s | train loss: %-22s | ms/step %.0f' % (
        name, '/'.join('%.3f' % math.exp(v[s]) for s in (1000, 2000, 3000) if s in v),
        '/'.join('%.3f' % t[s] for s in (1000, 2000, 3000) if s in t), lg[-1]['ms_per_step']))
if 'chain' in rows and 'fast' in rows:
    a, b = val(rows['chain']), val(rows['fast'])
    print('paired, chain -> fast (only the numerics path differs): ' + ' | '.join(
        '@%d: %.3f -> %.3f (%+.3f, %+.2f%%)' % (s, math.exp(a[s]), math.exp(b[s]), math.exp(b[s]) - math.exp(a[s]),
                                               (math.exp(b[s]) / math.exp(a[s]) - 1) * 100) for s in (1000, 2000, 3000) if s in a and s in b))
print('NUM PROBE DONE')
EOF
cat "$T/summary.out"
echo "NUM PROBE CHAIN DONE $(date '+%F %T')" >> "$ST"
