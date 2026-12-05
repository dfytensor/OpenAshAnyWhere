#!/bin/bash
# pre_probe.sh — 学习率探测之前的 GPU 诊断（约 9 分钟），随后直接进入 lr_probe.sh（5 臂，约 2.3 小时）
#   1. 叶子 kernel 剖析（默认交叉熵反向）      2. 叶子 kernel 剖析（交叉熵 bf16 反向）
#   3. 交叉熵补丁的梯度对照（修正后的两条参照） 4. lr_probe.sh
#   1 失败（剖析器仍不可用）则跳过 2；任何一项都不重试。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== pre_probe start $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "######## 1. leaf profile (default CE backward) ########"
PROFILE_LEAF_OUT=profile_leaf.out bash run_profile_leaf.sh 26
if grep -q "PROFILE LEAF DONE" profile_leaf.out 2>/dev/null; then
  echo "######## 2. leaf profile (bf16 CE backward) ########"
  PROFILE_LEAF_OUT=profile_leaf_ce.out OPENASH_CE_BF16_BWD=1 bash run_profile_leaf.sh 26
else
  echo "leaf profile unavailable - skipping the bf16-CE profile (no retry)"
fi
echo "######## 3. CE gradient comparison (corrected references) ########"
bash run_test_ce_bwd.sh
echo "######## 4. learning-rate probe (5 arms) ########"
bash lr_probe.sh
echo "=== pre_probe done $(date '+%F %T') ==="
