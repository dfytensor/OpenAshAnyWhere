#!/bin/bash
# run_nope_prechecks.sh — NOPE-1 发射前检查（GPU 空闲时约 6 分钟）：
#   1. 定律 #5（dms / dmk / dsk 默认路径对 HEAD 逐位）+ 后台的初始化哈希回归（预期：62 个不变 + v53dmn 为 NEW）
#   2. 冒烟（与链相同的数值路径、融合 AdamW）
#   3. L=2048 逐位置探针在现成 checkpoint 上试跑
#   4. 判读脚本用假输入试跑（避免像 LC-C4 那样在汇总步骤才报错）
#   5. 等初始化哈希回归结束并打印
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
if [ "$1" != "skip_law" ] && [ "$1" != "verdict_only" ]; then
echo "######## 1. law #5 + init regression (background) ########"
rm -f regress_shift_decode.out init_regression_dmp.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
fi
if [ -z "$1" ]; then
echo "######## 2. smoke ########"
rm -f smoke_nope.out
wsl_venv/bin/python -u smoke_nope.py fused > smoke_nope.out 2>&1; echo "smoke exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' smoke_nope.out
echo "######## 3. pos2048 probe dry run on existing checkpoints ########"
BENCH_KEYS=full_v53dmk_80k,full_gdn_160k wsl_venv/bin/python -u probe_pos2048.py > probe_pos2048_test.out 2>&1; echo "probe exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' probe_pos2048_test.out | tail -4
cp pos2048_results.json /tmp/pos2048_dryrun_backup.json 2>/dev/null
fi
echo "######## 4. verdict dry run on fake inputs ########"
wsl_venv/bin/python - <<'EOF'
import json, math
R = json.load(open('/mnt/f/OpenASH2605/v35_release/results/longrange_results_recall4_dsb.json', encoding='utf-8'))
R['A_len_ppl']['full_v53dmn_80k'] = R['A_len_ppl'].pop('full_v53dsb_80k')
R['A_len_ppl']['full_v53dmk_80k_g3'] = R['A_len_ppl']['full_v53dmk_80k']
R['C_pos']['full_v53dmn_80k'] = R['C_pos'].pop('full_v53dsb_80k')
for g in R['B_recall']:
    d = R['B_recall'][g]
    d['full_v53dmn_80k'] = d.pop('full_v53dsb_80k')
    d['full_v53dmk_80k_g3'] = d['full_v53dmk_80k']
json.dump(R, open('/tmp/fake_bench.json', 'w', encoding='utf-8'))
P = {}
for k in ('full_v53dmn_80k', 'full_v53dmk_80k_g3'):
    c = R['C_pos'][k if k != 'full_v53dmk_80k_g3' else 'full_v53dmk_80k']
    P[k] = {'buckets': c + c[::-1], 'overall': 7.0, 'near': 7.3, 'far': 6.9}
json.dump(P, open('/tmp/fake_pos.json', 'w', encoding='utf-8'))
EOF
NOPE_RESULTS=/tmp/fake_bench.json NOPE_POS2048=/tmp/fake_pos.json wsl_venv/bin/python -u verdict_nope.py > /tmp/verdict_dry.out 2>&1; echo "verdict dry-run exit=$?"
tail -8 /tmp/verdict_dry.out
if [ "$1" != "skip_law" ] && [ "$1" != "verdict_only" ]; then
echo "######## 5. wait for the init-hash regression ########"
n=0
until grep -q "init regression:" init_regression_dmp.out 2>/dev/null; do n=$((n + 1)); [ $n -ge 90 ] && { echo "TIMEOUT waiting for init regression"; break; }; sleep 6; done
cat init_regression_dmp.out
fi
echo "=== done $(date '+%F %T') ==="
