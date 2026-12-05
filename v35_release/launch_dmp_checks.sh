#!/bin/bash
# launch_dmp_checks.sh — v53dmp（状态位置码本）发射前检查：
#   ① 定律 #5 第一层（HEAD vs 工作区：dms / dmk / dsk 整段前向与 prefill 逐位；dms 连 60 步解码逐位）
#   ② 初始化哈希回归（应为 62 个变体：61 个不变 + v53dmp 新增）—— 后台
#   GPU 空闲，不需要显存上限
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "train_ab.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: a training process is alive"; exit 3; fi
rm -f open_ash_v3_head.py
bash run_py.sh regress_shift_decode.py
nohup bash -c 'wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_dmp.out 2>&1' > /dev/null 2>&1 &
sleep 3     # 教训（2026-12-03）：拉起后台进程后会话若立刻结束，进程在 exec 之前就被清掉
echo "init regression (62 archs expected) started in background: $(pgrep -fa 'init_regression.py' | grep -v pgrep | cut -c1-60)"
