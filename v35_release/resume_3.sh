#!/bin/bash
# resume_3.sh — 交叉熵反向优化（v5.3-CEB，默认关闭）：打补丁 → 定律 #5（默认路径逐位不变）→ 数值对照与耗时 → 300 步 loss 轨迹 A/B
#   单次执行、不自动重试。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=/mnt/e/OpenASH_loom/optim_test
echo "=== resume_3 start $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "######## 0. 打补丁 ########"
/mnt/f/OpenASH2605/.venv/Scripts/python.exe 'F:\OpenASH2605\patch_ce_bwd.py'
/mnt/f/OpenASH2605/.venv/Scripts/python.exe -c "import ast; ast.parse(open(r'F:\OpenASH2605\open_ash_v3.py', encoding='utf-8').read()); print('syntax OK')"
echo "######## 1. 定律 #5（默认路径：环境变量未设） ########"
rm -f regress_shift_decode.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. 数值对照与耗时 ########"
bash run_test_ce_bwd.sh
echo "######## 3. 300 步 loss 轨迹 A/B（AdamW, v53dmp；对照 = 接入回归的 ad_a：val ppl 103.32） ########"
rm -rf "$T/ad_ce"
OPENASH_CE_BF16_BWD=1 wsl_venv/bin/python -u train_ab.py --arch v53dmp --warmup 50 --eval_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt --steps 300 --out "$T/ad_ce" > "$T/ad_ce.log" 2>&1; echo "   exit=$? $(date '+%T')"
wsl_venv/bin/python - <<'EOF'
import json, math, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/optim_test'
def rows(d):
    lg = json.load(open('%s/%s/train_log.json' % (T, d), encoding='utf-8'))['log']
    return {r['step']: r for r in lg}
a, c = rows('ad_a'), rows('ad_ce')
print('%6s %14s %18s %10s' % ('step', 'AdamW (fp32)', 'AdamW (bf16-bwd)', 'ms/step'))
for s in sorted(c):
    if s in a:
        print('%6d %14.4f %18.4f %10.0f' % (s, a[s]['loss'], c[s]['loss'], c[s]['ms_per_step']))
print('val ppl @300: fp32-bwd %.3f | bf16-bwd %.3f' % (math.exp(a[300]['val_loss']), math.exp(c[300]['val_loss'])))
EOF
echo "=== resume_3 done $(date '+%F %T') ==="
