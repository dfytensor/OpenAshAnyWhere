#!/bin/bash
# cpu_info.sh — WSL 侧 CPU 配置与 torch 版本（只读，不占 GPU）
cd /mnt/f/OpenASH2605
echo "=== CPU ==="
nproc
grep -m1 "model name" /proc/cpuinfo
grep -c ^processor /proc/cpuinfo
echo "=== 内存 ==="
free -g | head -2
echo "=== torch / Python 版本 ==="
wsl_venv/bin/python - <<'EOF'
import torch, sys, os
print('torch', torch.__version__, '| python', sys.version.split()[0], '| cuda', torch.version.cuda)
print('torch threads', torch.get_num_threads(), '| interop', torch.get_num_interop_threads())
print('cuda available (not used):', torch.cuda.is_available())
EOF
echo "=== 训练进程当前线程数 / CPU ==="
P=$(pgrep -f "train_ab.py --arch v53dn" | head -1)
echo "pid=$P threads=$(ls /proc/$P/task 2>/dev/null | wc -l)"
ps -o pid,nlwp,pcpu,etimes,times,comm -p "$P" | tail -1
