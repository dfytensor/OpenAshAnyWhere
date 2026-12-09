#!/bin/bash
# run_smoke_sm2.sh — SM-2 两条臂的冒烟（smoke_lean.py 以环境变量换成 v53dw / v53zd）。开关 = TF3 配置（六个；dy@80k 训练时的配置）。
#   v53dw = dy + 侧记忆 4 头 × 256（FFN 缩到 1408）；v53zd = 对照臂，只把 FFN 缩到 1408。输出 smoke_<arch>.out。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
unset OPENASH_TRITON_FUSE4 OPENASH_TRITON_FUSE5 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK
rc_all=0
for a in v53dw:104994557 v53zd:95163357; do
  ar=${a%%:*}; pe=${a##*:}
  echo "=== $ar"
  env LEAN_ARCH=$ar LEAN_EXPECTED_PARAMS=$pe LEAN_EXPECTED_EM=full wsl_venv/bin/python -u smoke_lean.py fused > smoke_$ar.out 2>&1
  rc=$?
  [ $rc -ne 0 ] && rc_all=1
  grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' smoke_$ar.out | tail -12
done
exit $rc_all
