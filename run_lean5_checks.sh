#!/bin/bash
# run_lean5_checks.sh — 第五批（读出免转换 + TF4 + TF5）的收尾检查，约 20 分钟。提交之前跑。
#   1. 定律 #5 + 初始化哈希回归（后台）
#   2. 现行链 / 第二批 / TF2 / TF3 四种既有配置：与存档逐字节比较（TF4、TF5 默认关闭，必须全部不变）
#   3. dmk 在 TF5 配置（全部开关）下的指纹首次存档；dy 在 TF3 / TF4 / TF5 配置下的指纹
#   4. 等初始化哈希回归结束
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_lean5_checks start $(date '+%F %T') ==="
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
echo "######## 1. law #5 + init regression (background) ########"
rm -f regress_shift_decode.out init_regression_dmp.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. chain / second-batch / TF2 / TF3 configs: bitwise vs the records ########"
bash run_hash_fused.sh hash_fused_step_lean5_chain.out chain
bash run_hash_fused.sh hash_fused_step_lean5_new.out new
bash run_hash_fused.sh hash_fused_step_lean5_tf2.out tf2
bash run_hash_fused.sh hash_fused_step_lean5_tf3.out tf3
for cfg in chain new tf2 tf3; do
  grep -E '^1\)|^2\)|^3\)' hash_fused_step_tf3_$cfg.out > /tmp/l5_ref_$cfg.txt
  grep -E '^1\)|^2\)|^3\)' hash_fused_step_lean5_$cfg.out > /tmp/l5_now_$cfg.txt
  if cmp -s /tmp/l5_ref_$cfg.txt /tmp/l5_now_$cfg.txt; then echo "$cfg-CONFIG BITWISE UNCHANGED"; else echo "$cfg-CONFIG DIFFERS"; diff /tmp/l5_ref_$cfg.txt /tmp/l5_now_$cfg.txt; fi
done
echo "######## 3. dmk under TF5 (all switches): first record; dy under TF3 / TF4 / TF5 ########"
bash run_hash_fused.sh hash_fused_step_lean5_tf5_dmk.out tf5
grep -E '^arch|^1\)|^2\)|^3\)|^peak' hash_fused_step_lean5_tf5_dmk.out
grep -E '^1\)|^2\)|^3\)' hash_fused_step_tf3_tf3.out | sed 's/^/   TF3: /'
bash run_hash_dy.sh lean5_tf3
bash run_hash_dy.sh lean5_tf4 tf4
bash run_hash_dy.sh lean5_tf5 tf5
echo "######## 4. wait for the init-hash regression ########"
n=0
until grep -q "init regression:" init_regression_dmp.out 2>/dev/null; do n=$((n + 1)); [ $n -ge 90 ] && { echo "TIMEOUT waiting for init regression"; break; }; sleep 6; done
tail -2 init_regression_dmp.out
echo "=== run_lean5_checks done $(date '+%F %T') ==="
