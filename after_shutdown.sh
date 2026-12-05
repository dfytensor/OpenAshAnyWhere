#!/bin/bash
# after_shutdown.sh — wsl --shutdown 之后：确认 WSL 已回来、本地副本还在、GPU 可用；然后跑梯度确定性探测
cd /mnt/f/OpenASH2605
echo "=== now $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') ==="
echo "dmuon pkg in ext4: $(ls /root/dmuon_pkg 2>&1 | tr '\n' ' ')"
wsl_venv/bin/python -c "import torch; x = torch.ones(64, 64, device='cuda'); print('cuda ok:', float((x @ x).sum().item()) == 262144.0, '| torch', torch.__version__)" 2>&1 | grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /"
if pgrep -f "train_ab.py|profile_|prelaunch" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
bash run_probe_grad_determinism.sh
