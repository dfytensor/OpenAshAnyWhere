#!/bin/bash
# smoke_sm.sh — SM-1 两条臂的冒烟包装。本脚本的全部输出（含结论）写 smoke_sm.out——chain_sm.sh 盯着并在最后检查的就是这个文件。
#   两条臂各跑 smoke_lean.py（参数与开关、解码一致性、续块一致性、融合对 eager、一步训练），开关 = TF3 配置。
cd /mnt/f/OpenASH2605
exec > smoke_sm.out 2>&1
bash run_smoke_sm.sh
rc=$?
if [ $rc -eq 0 ] && grep -q "LEAN SMOKE PASS" smoke_v53dz.out && grep -q "LEAN SMOKE PASS" smoke_v53zc.out; then
  echo "SM SMOKE PASS"
else
  echo "SM SMOKE FAIL"
fi
