#!/bin/bash
# resume_2.sh — 机器恢复后的第 2 步（交接清单 2）：确定性查表合入后的验证
#   a) 查表的正确性与 GPU 确定性（Windows 原生栈）  b) 定律 #5 + 冒烟  c) DMuon 续训逐位等价
#   单次执行、不自动重试。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== resume_2 start $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "######## a. 确定性查表：CPU 与 GPU ########"
/mnt/f/OpenASH2605/.venv/Scripts/python.exe 'F:\OpenASH2605\test_pos_code.py' 2>&1 | grep -v -E "warning|remark:|include|define|note:|\^~"
/mnt/f/OpenASH2605/.venv/Scripts/python.exe 'F:\OpenASH2605\test_pos_code.py' --cuda 2>&1 | grep -v -E "warning|remark:|include|define|note:|\^~"
echo "######## b. 定律 #5 + 冒烟 ########"
rm -f init_regression_dmp.out
bash launch_dmp_checks.sh | grep -E "BITWISE|DIFFERS|REGRESSION|peak|started"
bash run_smoke_dmp.sh | grep -v -E "^exit=|fastdata|^\[[0-9]"
echo "######## c. DMuon 续训逐位等价 ########"
bash test_resume_dmuon.sh
echo "=== resume_2 done $(date '+%F %T') ==="
