#!/bin/bash
# run_idshare_tests.sh — add_idshare.py 打上补丁之后的回归与新开关的功能检查（只读权重；GPU 空闲时约 4 分钟）。GPU 上有训练进程时拒绝运行。
#   A 默认数值路径：旧 checkpoint 逐位回归 + 一步训练逐位      B dy@80k 的六开关路径：同一套逐位回归
#   C 新开关（v53dyi）的功能检查                              D 初始化哈希回归（默认变体 0 变化；v53dyi 应被报告为 NEW）
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[c]hain_" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rc=0
echo "== A. default numerical path: bitwise regression (old checkpoint dy@80k + one training step) =="
wsl_venv/bin/python -u regress_idshare.py > regress_idshare_default.out 2>&1; a=$?; rc=$((rc | a))
grep -E 'numerical path|window|one training step|REGRESSION|Traceback|Error' regress_idshare_default.out | tail -8
echo "== B. six acceleration switches of dy@80k: the same regression =="
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 \
OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096 wsl_venv/bin/python -u regress_idshare.py > regress_idshare_tf3.out 2>&1; b=$?; rc=$((rc | b))
grep -E 'numerical path|window|one training step|REGRESSION|Traceback|Error' regress_idshare_tf3.out | tail -8
echo "== C. the new switch (v53dyi): functional checks =="
OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 \
OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096 wsl_venv/bin/python -u test_idshare.py > test_idshare.out 2>&1; c=$?; rc=$((rc | c))
grep -vE 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata|^\s*$' test_idshare.out | tail -9
echo "== D. init hash regression =="
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_idshare.out 2>&1; d=$?; rc=$((rc | d))
grep -E 'NEW|MISSING|CHANGED|init regression' init_regression_idshare.out | tail -6
echo "IDSHARE TESTS rc=$rc (A=$a B=$b C=$c D=$d)"
exit $rc
