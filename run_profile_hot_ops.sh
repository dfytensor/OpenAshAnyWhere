#!/bin/bash
# run_profile_hot_ops.sh — 压耗时用的热点表（profile_hot_ops.py），四个加速开关全开。GPU 空闲时约 2 分钟。
#   用法：bash run_profile_hot_ops.sh [stack]   带 stack 时同时记录 Python 堆栈（CPU 更慢，kernel 时长不受影响），用来标源码行。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 方括号写法让 pgrep 不会匹配到本脚本自己的命令行（脚本名里含 profile_）
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sft.py|[t]rain_grpo|[p]rofile_state_cost.py|[p]rofile_hot_ops.py|[l]r_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
if [ "$1" = "tf2" ]; then export OPENASH_TRITON_FUSE2=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096; else unset OPENASH_TRITON_FUSE2 OPENASH_CE_FWD_CHUNK OPENASH_CE_BWD_CHUNK; fi
if [ "$1" = "stack" ]; then export WITH_STACK=1 DEBUG_STACK=1; else unset WITH_STACK DEBUG_STACK; fi
wsl_venv/bin/python -u profile_hot_ops.py > profile_hot_ops.out 2>&1
echo "profile_hot_ops exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' profile_hot_ops.out
