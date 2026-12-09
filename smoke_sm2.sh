#!/bin/bash
# smoke_sm2.sh — SM-2 两条臂的冒烟包装。本脚本的全部输出（含结论）写 smoke_sm2.out——chain_sm2.sh 盯着并在最后检查的就是这个文件。
#   两条臂各跑 smoke_lean.py（参数与开关、解码一致性、续块一致性、融合对 eager、一步训练），开关 = TF3 配置。
#   v53dw = dy + 侧记忆 4 头 × 256（FFN 缩到 1408）；v53zd = 对照臂，只把 FFN 缩到 1408。输出 smoke_<arch>.out。
cd /mnt/f/OpenASH2605
exec > smoke_sm2.out 2>&1
bash run_smoke_sm2.sh
rc=$?
if [ $rc -eq 0 ] && grep -q "LEAN SMOKE PASS" smoke_v53dw.out && grep -q "LEAN SMOKE PASS" smoke_v53zd.out; then
  echo "SM2 SMOKE PASS"
else
  echo "SM2 SMOKE FAIL"
fi
