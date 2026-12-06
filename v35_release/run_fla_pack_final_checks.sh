#!/bin/bash
# run_fla_pack_final_checks.sh — v5.4-FP 收尾检查（GPU 空闲时约 4 分钟）：
#   1. 定律 #5：最终代码下默认路径对 HEAD 逐位不变
#   2. 冒烟（全部融合打开）：参数量 / 钳位 / 位置敏感 / 解码一致性（含分块续算，走携带前一位置键的路径）/ 一步训练
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_fla_pack_final_checks start $(date '+%F %T') ==="
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "######## 1. law #5 (final code, default path) ########"
rm -f regress_shift_decode.out init_regression_dmp.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. smoke with every fusion on ########"
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 bash run_smoke_dmp.sh
echo "######## 3. wait for the init-hash regression ########"
n=0
until grep -q "init regression:" init_regression_dmp.out 2>/dev/null; do n=$((n + 1)); [ $n -ge 60 ] && { echo "TIMEOUT waiting for init regression"; break; }; sleep 6; done
tail -2 init_regression_dmp.out
echo "=== run_fla_pack_final_checks done $(date '+%F %T') ==="
