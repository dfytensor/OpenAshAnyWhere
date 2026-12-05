#!/bin/bash
# run_fused_validation.sh — RECALL-5 发射前的加速项验证（GPU 空闲时约 12 分钟）。探测结束后运行。
#   0. 腾 E: 盘空间（只删今天探测与接入测试的权重，日志都留着）  1. 定律 #5（默认路径逐位不变）
#   2. 融合内核全尺寸数值 + 耗时     3. 完整模型：梯度偏差 + 交替计时     4. 300 步 loss 轨迹 A/B
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_fused_validation start $(date '+%F %T') ==="
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
T=/mnt/e/OpenASH_loom
echo "######## 0. E: space ########"
df -h /mnt/e | tail -1
if grep -q "LR PROBE DONE" lr_probe.out 2>/dev/null; then
  # 探测汇总已生成（lr_probe.out），各臂的日志在 lr_probe/<臂>.log；权重只是 3000 步的中间产物，可由日志复现
  for a in adamw muon0.01 muon0.02 muon0.04 muon0.02ce; do rm -f "$T/lr_probe/$a/resume_latest.pt"; done
  for a in head new dm_a dm_b ad_a; do rm -f "$T/optim_test/$a/model.pt" "$T/optim_test/$a/resume_latest.pt"; done
  echo "removed probe / integration-test weights (logs kept)"
fi
df -h /mnt/e | tail -1
echo "######## 1. law #5 (default path must stay bitwise) ########"
rm -f regress_shift_decode.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. fused kernels: full shapes + timing ########"
bash run_test_fused_full.sh
echo "######## 3. full model: gradient deviation + interleaved timing ########"
OPENASH_TRITON_FUSE=1 bash run_py.sh test_fused_step.py
echo "######## 4. 300-step A/B (AdamW): default / ce-bf16 / ce-bf16+fused ########"
C2="--arch v53dmp --warmup 50 --eval_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt"
rm -rf "$T/optim_test/ad_tf"
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 wsl_venv/bin/python -u train_ab.py $C2 --steps 300 --out "$T/optim_test/ad_tf" > "$T/optim_test/ad_tf.log" 2>&1; echo "   exit=$? $(date '+%T')"
wsl_venv/bin/python - <<'EOF'
import json, math, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/optim_test'
rows = {}
for d, name in (('ad_a', 'default'), ('ad_ce', 'ce-bf16'), ('ad_tf', 'ce-bf16+fused')):
    try:
        rows[name] = {r['step']: r for r in json.load(open('%s/%s/train_log.json' % (T, d), encoding='utf-8'))['log']}
    except Exception as e:
        print(name, 'no log:', repr(e)[:70])
steps = (100, 200, 300)
print('%-16s %14s %14s %14s %10s %12s' % ('config', 'loss@100', 'loss@200', 'loss@300', 'ms/step', 'val ppl@300'))
for name, lg in rows.items():
    print('%-16s %14s %14s %14s %10s %12s' % (
        name, *['%.4f' % lg[s]['loss'] if s in lg else '-' for s in steps],
        '%.0f' % lg[max(lg)]['ms_per_step'] if lg else '-',
        '%.3f' % math.exp(lg[300]['val_loss']) if 300 in lg and 'val_loss' in lg[300] else '-'))
EOF
rm -f "$T/optim_test/ad_tf/model.pt"
echo "=== run_fused_validation done $(date '+%F %T') ==="
