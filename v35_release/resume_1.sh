#!/bin/bash
# resume_1.sh — 机器恢复后的第 1 步（交接清单 1）：DMuon 副本确认 → GPU 体检 → 定律 #5 回归 → 冒烟 → 初始化哈希
#   单次执行、不自动重试：若再出 MCE，应当停下来看证据，而不是盲目重跑。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== resume_1 start $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
if pgrep -f "train_ab.py|train_sft.py|train_grpo|profile_|lr_probe" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
echo "######## 0. DMuon 副本（幂等） ########"
bash install_dmuon_wsl.sh 2>&1 | grep -E "installed|sha256|backend|1st|2nd"
echo "######## 1. GPU 体检 ########"
bash run_gpu_health.sh 1
echo "######## 2. 定律 #5（HEAD 对工作区，旧变体逐位）+ 初始化哈希（后台） ########"
rm -f init_regression_dmp.out
bash launch_dmp_checks.sh
echo "######## 3. 冒烟（v53dmp） ########"
bash run_smoke_dmp.sh | grep -v "^exit="
echo "######## 4. 等初始化哈希回归结束 ########"
n=0
until grep -q "init regression:" init_regression_dmp.out 2>/dev/null; do n=$((n + 1)); [ $n -ge 60 ] && { echo "TIMEOUT waiting for init regression"; break; }; sleep 6; done
tail -2 init_regression_dmp.out
echo "=== resume_1 done $(date '+%F %T') ==="
