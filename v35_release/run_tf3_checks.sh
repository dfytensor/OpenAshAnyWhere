#!/bin/bash
# run_tf3_checks.sh — 第四批提速（衰减扫描前向死代码、MoE 全选中快路径、TF3 衰减扫描反向重写）的收尾检查，约 12 分钟。
#   两项逐位不变的改动对默认路径与既有配置都必须逐字节相同；TF3 默认关闭。提交之前跑。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== run_tf3_checks start $(date '+%F %T') ==="
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
echo "######## 1. law #5 + init regression (background) ########"
rm -f regress_shift_decode.out init_regression_dmp.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION"
echo "######## 2. chain / second-batch / NOPE configs: bitwise vs the records ########"
bash run_hash_fused.sh hash_fused_step_tf3_chain.out chain
bash run_hash_fused.sh hash_fused_step_tf3_new.out new
bash run_hash_fused.sh hash_fused_step_tf3_tf2.out tf2
bash run_hash_fused.sh hash_fused_step_tf3_tf3.out tf3
grep -E '^1\)|^2\)|^3\)' hash_fused_step_before.out > /tmp/h3_chain.txt
grep -E '^1\)|^2\)|^3\)' hash_fused_step_new.out > /tmp/h3_new.txt
grep -E '^1\)|^2\)|^3\)' hash_fused_step_tf2.out > /tmp/h3_tf2.txt
grep -E '^1\)|^2\)|^3\)' hash_fused_step_tf3_tf3.out > /tmp/h3_tf3.txt
for cfg in chain new tf2 tf3; do
  grep -E '^1\)|^2\)|^3\)' hash_fused_step_tf3_$cfg.out > /tmp/h3_now_$cfg.txt
  if [ "$cfg" = "tf3" ]; then echo "tf3 (fourth batch) hash recorded: $(cat /tmp/h3_now_tf3.txt | tr '\n' ' ')"; continue; fi
  if cmp -s /tmp/h3_$cfg.txt /tmp/h3_now_$cfg.txt; then echo "$cfg-CONFIG BITWISE UNCHANGED"; else echo "$cfg-CONFIG DIFFERS"; diff /tmp/h3_$cfg.txt /tmp/h3_now_$cfg.txt; fi
done
echo "######## 3. wait for the init-hash regression ########"
n=0
until grep -q "init regression:" init_regression_dmp.out 2>/dev/null; do n=$((n + 1)); [ $n -ge 90 ] && { echo "TIMEOUT waiting for init regression"; break; }; sleep 6; done
tail -2 init_regression_dmp.out
echo "######## 4. timing vs GDN (all speedups incl. TF3) ########"
bash run_timing_gdn_gap.sh
echo "=== run_tf3_checks done $(date '+%F %T') ==="
