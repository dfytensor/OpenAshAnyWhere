#!/bin/bash
# run_fla_pack_validation2.sh — v5.4-FP 验证的第二轮：启用条件放宽到 bf16 的 c_tok 之后，重跑内核测试、
#   完整模型的梯度偏差与交替计时、300 步对照。补丁已打（run_fla_pack_validation.sh 的第 0 步），定律 #5 已过且不受这轮改动影响
#   （默认路径下 _pack 恒为 False）。GPU 空闲时约 9 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_fla_pack_validation2 start $(date '+%F %T') ==="
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
T=/mnt/e/OpenASH_loom/optim_test
echo "######## 1. kernel test ########"
wsl_venv/bin/python -u test_fla_pack.py --time > test_fla_pack.out 2>&1; echo "exit=$? -> test_fla_pack.out"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /|_warn_once" test_fla_pack.out | tail -40
echo "######## 2. full model: gradient deviation + interleaved timing ########"
OPENASH_TRITON_FUSE=1 bash run_py.sh test_fused_step.py
echo "######## 3. 300-step A/B: default / ce-bf16 / ce+fused / ce+fused+flapack ########"
C2="--arch v53dmp --warmup 50 --eval_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --data minimind_data/pretrain_cached_30000_384.pt"
rm -rf "$T/ad_fp"
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 wsl_venv/bin/python -u train_ab.py $C2 --steps 300 --out "$T/ad_fp" > "$T/ad_fp.log" 2>&1; echo "   exit=$? $(date '+%T')"
wsl_venv/bin/python - <<'EOF'
import json, math, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
T = '/mnt/e/OpenASH_loom/optim_test'
rows = {}
for d, name in (('ad_a', 'default'), ('ad_ce', 'ce-bf16'), ('ad_tf', 'ce+fused'), ('ad_fp', 'ce+fused+flapack')):
    try:
        rows[name] = {r['step']: r for r in json.load(open('%s/%s/train_log.json' % (T, d), encoding='utf-8'))['log']}
    except Exception as e:
        print(name, 'no log:', repr(e)[:70])
print('%-20s %10s %10s %10s %10s %13s' % ('config', 'loss@100', 'loss@200', 'loss@300', 'ms/step', 'val ppl@300'))
for name, lg in rows.items():
    print('%-20s %10s %10s %10s %10s %13s' % (
        name, *['%.4f' % lg[s]['loss'] if s in lg else '-' for s in (100, 200, 300)],
        '%.0f' % lg[max(lg)]['ms_per_step'] if lg else '-',
        '%.3f' % math.exp(lg[300]['val_loss']) if 300 in lg and 'val_loss' in lg[300] else '-'))
EOF
rm -f "$T/ad_fp/model.pt"
echo "=== run_fla_pack_validation2 done $(date '+%F %T') ==="
