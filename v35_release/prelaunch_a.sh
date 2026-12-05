#!/bin/bash
# prelaunch_a.sh — 发射前 A 段（幂等，可被 Windows 侧反复调用）：接入回归收尾 → 叶子 kernel 剖析
#   被拆机打断后再调用时：已完成的段自动跳过。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=/mnt/e/OpenASH_loom/optim_test
if ! grep -q "OPTIM INTEGRATION TEST DONE" optim_test_summary.out 2>/dev/null; then
  if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
  if [ -f "$T/ad_a/model.pt" ]; then
    echo "part 3 already trained; summary only"; bash run_py.sh optim_test_summary.py
  else
    bash test_optim_integration_finish.sh
  fi
else
  echo "integration test summary already done"
fi
if ! grep -q "PROFILE LEAF DONE" profile_leaf.out 2>/dev/null; then
  echo; echo "################ leaf-kernel profile ################"
  rm -f profile_leaf.out
  bash run_profile_leaf.sh 24
else
  echo "leaf profile already done"
fi
