#!/bin/bash
# run_fla_pack_validation.sh — FLA 输入打包融合内核（v5.4-FP）的验证。GPU 空闲时约 22 分钟。
#   0. 打补丁（eager 两段代码原样搬进 else 分支）  1. 定律 #5（默认路径逐位不变；同时验证搬运无误）
#   2. 内核对 eager 参考实现的数值对照 + 耗时     3. 完整模型：梯度偏差 + 四种配置交替计时
#   4. 300 步 loss 轨迹对照。不提交（提交前人工过一遍输出）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_fla_pack_validation start $(date '+%F %T') ==="
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
if git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh'; then :; else echo "ABORT: tracked .py/.sh already differ from HEAD before patching"; exit 3; fi
T=/mnt/e/OpenASH_loom/optim_test
echo "######## 0. patch ########"
/mnt/f/OpenASH2605/.venv/Scripts/python.exe 'F:\OpenASH2605\patch_fla_pack.py'
/mnt/f/OpenASH2605/.venv/Scripts/python.exe -c "import ast; ast.parse(open(r'F:\OpenASH2605\open_ash_v3.py', encoding='utf-8').read()); print('syntax OK')"
git diff --stat -- open_ash_v3.py | tail -1
echo "######## 1. law #5 (default path must stay bitwise) ########"
rm -f regress_shift_decode.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. kernel test ########"
wsl_venv/bin/python -u test_fla_pack.py --time > test_fla_pack.out 2>&1; echo "exit=$? -> test_fla_pack.out"
grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /|_warn_once" test_fla_pack.out | tail -34
echo "######## 3. full model: gradient deviation + interleaved timing ########"
OPENASH_TRITON_FUSE=1 bash run_py.sh test_fused_step.py
echo "######## 4. 300-step A/B: default / ce-bf16 / ce+fused / ce+fused+flapack ########"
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
echo "=== run_fla_pack_validation done $(date '+%F %T') ==="
