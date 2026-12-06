#!/bin/bash
# run_bf16_speed_checks.sh — 两个新加速项（v5.5-FB 主记忆 FLA bf16 入 / v5.5-CG 交叉熵反向矩阵乘 bf16）的发射前检查。
#   GPU 空闲时约 15 分钟。必须在提交之前跑：定律 #5 与「融合路径逐位不变」都以 HEAD（改动前的代码）为参照。
#   1. 定律 #5：默认路径对 HEAD 逐位不变（regress_shift_decode.py），并在后台起初始化哈希回归
#   2. 现行链的配置（CEB + TF + FP，两个新项关闭）下 hash_fused_step.py 的输出与改动前逐字节相同
#   3. 等初始化哈希回归结束
#   4. 冒烟（全部加速项打开，含两个新项）：参数量 / 钳位 / 位置敏感 / 解码一致性 / 一步训练
#   5. test_bf16_speed.py：数值偏差 + 同进程交替计时 + 续块前向 + 300 步配对训练
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_bf16_speed_checks start $(date '+%F %T') ==="
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
[ -f hash_fused_step_before.out ] || { echo "REFUSING: hash_fused_step_before.out (recorded before the code change) is missing"; exit 4; }
echo "######## 1. law #5 (final code, default path) ########"
rm -f regress_shift_decode.out init_regression_dmp.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. fused path with the two new switches off: bitwise vs before the change ########"
rm -f hash_fused_step_after.out
bash run_hash_fused.sh hash_fused_step_after.out
grep -E 'flags|^1\)|^2\)|^3\)|exit=' hash_fused_step_before.out > /tmp/hfs_before.txt
grep -E 'flags|^1\)|^2\)|^3\)|exit=' hash_fused_step_after.out > /tmp/hfs_after.txt
cat /tmp/hfs_after.txt
if cmp -s /tmp/hfs_before.txt /tmp/hfs_after.txt; then echo "FUSED-PATH BITWISE UNCHANGED"; else echo "FUSED-PATH DIFFERS"; diff /tmp/hfs_before.txt /tmp/hfs_after.txt; fi
echo "######## 3. wait for the init-hash regression ########"
n=0
until grep -q "init regression:" init_regression_dmp.out 2>/dev/null; do n=$((n + 1)); [ $n -ge 90 ] && { echo "TIMEOUT waiting for init regression"; break; }; sleep 6; done
tail -2 init_regression_dmp.out
echo "######## 4. smoke with every speedup on ########"
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 bash run_smoke_dmp.sh
echo "######## 5. test_bf16_speed ########"
OPENASH_TRITON_FUSE=1 wsl_venv/bin/python -u test_bf16_speed.py > test_bf16_speed.out 2>&1; echo "test_bf16_speed exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_bf16_speed.out
echo "=== run_bf16_speed_checks done $(date '+%F %T') ==="
