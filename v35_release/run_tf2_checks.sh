#!/bin/bash
# run_tf2_checks.sh — 第三批压耗时（融合 AdamW、交叉熵分块、v5.6-TF2）的发射前检查。GPU 空闲时约 20 分钟。
#   必须在提交之前跑：定律 #5 与两种配置的逐字节比对都以 HEAD（改动前的代码）为参照。
#   1. 定律 #5：默认路径对 HEAD 逐位不变（regress_shift_decode.py），并在后台起初始化哈希回归
#   2. 现行链配置（CEB + TF + FP）与第二批配置（再加 FB + CG）下 hash_fused_step.py 的输出与改动前逐字节相同
#      ——交叉熵前向「权重只转一次」按设计是逐位不变的，这一步就是它的证明
#   3. 等初始化哈希回归结束
#   4. test_fused_hot_ops.py（两个新算子对参考实现）
#   5. test_tf2_speed.py（完整模型：数值 + 交替计时 + 300 步配对训练）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_tf2_checks start $(date '+%F %T') ==="
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sft.py|[t]rain_grpo|[t]est_bf16|[t]est_tf2|[t]est_fused" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
[ -f hash_fused_step_before.out ] && [ -f hash_fused_step_new.out ] || { echo "REFUSING: reference hashes (hash_fused_step_before.out / _new.out) are missing"; exit 4; }
echo "######## 1. law #5 (final code, default path) ########"
rm -f regress_shift_decode.out init_regression_dmp.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. chain config and second-batch config: bitwise vs before the change ########"
grep -E 'flags|^1\)|^2\)|^3\)' hash_fused_step_before.out > /tmp/hf_chain_ref.txt
grep -E 'flags|^1\)|^2\)|^3\)' hash_fused_step_new.out > /tmp/hf_new_ref.txt
bash run_hash_fused.sh hash_fused_step_after2.out chain
grep -E 'flags|^1\)|^2\)|^3\)' hash_fused_step_after2.out > /tmp/hf_chain_now.txt
bash run_hash_fused.sh hash_fused_step_after3.out new
grep -E 'flags|^1\)|^2\)|^3\)' hash_fused_step_after3.out > /tmp/hf_new_now.txt
cat /tmp/hf_chain_now.txt /tmp/hf_new_now.txt
if cmp -s /tmp/hf_chain_ref.txt /tmp/hf_chain_now.txt; then echo "CHAIN-CONFIG BITWISE UNCHANGED"; else echo "CHAIN-CONFIG DIFFERS"; diff /tmp/hf_chain_ref.txt /tmp/hf_chain_now.txt; fi
if cmp -s /tmp/hf_new_ref.txt /tmp/hf_new_now.txt; then echo "SECOND-BATCH-CONFIG BITWISE UNCHANGED"; else echo "SECOND-BATCH-CONFIG DIFFERS"; diff /tmp/hf_new_ref.txt /tmp/hf_new_now.txt; fi
bash run_hash_fused.sh hash_fused_step_tf2.out tf2
grep -E 'flags|^1\)|^2\)|^3\)' hash_fused_step_tf2.out
echo "######## 3. wait for the init-hash regression ########"
n=0
until grep -q "init regression:" init_regression_dmp.out 2>/dev/null; do n=$((n + 1)); [ $n -ge 90 ] && { echo "TIMEOUT waiting for init regression"; break; }; sleep 6; done
tail -2 init_regression_dmp.out
echo "######## 4. unit test ########"
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1
wsl_venv/bin/python -u test_fused_hot_ops.py > test_fused_hot_ops.out 2>&1; echo "unit exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_fused_hot_ops.out
echo "######## 5. test_tf2_speed ########"
wsl_venv/bin/python -u test_tf2_speed.py > test_tf2_speed.out 2>&1; echo "test_tf2_speed exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_tf2_speed.out
echo "=== run_tf2_checks done $(date '+%F %T') ==="
